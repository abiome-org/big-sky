#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using geom_ops::append_mesh;
constexpr auto concrete = mat_id(B::WeatheredConcrete);
constexpr auto zinc = mat_id(B::GalvanizedSteel), rust = mat_id(B::RustedSteel);
constexpr auto dark = mat_id(B::DarkInterior);
constexpr Vec3 Y{0, 1, 0}, Z{0, 0, 1};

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

constexpr float deck = .16f, rail = .52f; // Membrane, and top of dunnage above it

struct Penthouse {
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
    MaterialId sheet(const char *name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(finish(dark, name, rgb, nir, rough));
        m.micro_detail = D::MembraneRoof;
        m.bump_strength = .07f;
        m.bump_scale = 12;
        m.density_kg_m3 = 1100;
        m.thermal_emissivity = .92f;
        m.combustibility = .42f;
        return asset.custom_materials.set_material(m);
    }
    Frame group(const char *name, PartId part, Mat4 xf = {}) {
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part, xf};
    }

    float x = .5f * clampf(params.get_float("width", 10), 9.4f, 16);
    float y = .5f * clampf(params.get_float("depth", 8), 7.4f, 14);

    PartId slab = asset.register_part("Roof deck and curb", "building.roof");
    PartId cover = asset.register_part("Membrane and walkway", "building.roof");
    PartId steel = asset.register_part("Steel dunnage", "structure.frame");
    PartId units = asset.register_part("Packaged rooftop units", "building.hvac");
    PartId ducts = asset.register_part("Insulated ductwork", "building.duct");
    PartId fans = asset.register_part("Centrifugal exhaust fans", "building.exhaust_fan");
    PartId power = asset.register_part("Conduit and disconnects", "utility.electrical");
    PartId gas = asset.register_part("Gas and condensate pipe", "utility.pipe");
    PartId guard = asset.register_part("Safety guardrail", "building.guardrail");

    MaterialId paint(const char *name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(finish(mat_id(B::StandingSeamSteel), name, rgb, nir, rough));
        m.metallic = .06f;
        m.micro_detail = D::SnowSparkle; // Fine orange peel without spangle
        m.bump_strength = .02f;
        m.weathering_tint = {.13f, .098f, .066f};
        return asset.custom_materials.set_material(m);
    }
    MaterialId almond = paint("almond_enamel", {.46f, .43f, .362f}, .5f, .48f);
    MaterialId grey = paint("machine_grey", {.27f, .28f, .275f}, .31f, .5f);
    MaterialId yellow = paint("safety_yellow", {.67f, .35f, .02f}, .63f, .46f);
    MaterialId primer = paint("dunnage_primer", {.19f, .2f, .2f}, .22f, .62f);
    MaterialId red = paint("disconnect_red", {.4f, .03f, .02f}, .45f, .5f);
    MaterialId black = finish(dark, "neoprene", {.032f, .031f, .029f}, .045f, .82f);
    MaterialId spun = finish(zinc, "spun_aluminum", {.5f, .505f, .5f}, .52f, .34f);
    MaterialId lagging = finish(zinc, "embossed_jacket", {.43f, .435f, .43f}, .46f, .5f);
    MaterialId coil = finish(zinc, "coil_fin_stock", {.12f, .125f, .13f}, .14f, .55f);
    MaterialId copper = finish(zinc, "oxidized_copper", {.19f, .095f, .055f}, .3f, .5f);
    MaterialId decal = finish(dark, "vinyl_label", {.6f, .6f, .57f}, .62f, .5f);
    MaterialId timber = finish(mat_id(B::WeatheredTimber), "treated_sleeper", {.165f, .135f, .088f}, .3f, .86f);
    MaterialId pvc = finish(dark, "pvc_pipe", {.56f, .555f, .52f}, .6f, .5f);
    MaterialId tread = finish(dark, "walkway_tread", {.2f, .197f, .188f}, .22f, .9f);
    MaterialId ply = sheet("weathered_tpo", {.5f, .49f, .455f}, .53f, .66f);

    // Sheet-metal panel with a rolled edge and rain washes from its head.
    void panel(Frame f, float w, float h, MaterialId id, float tone = 0, float down = 0) const {
        f.box({0, -.012f, h / 2}, {w, .03f, h}, id, .006f, tone - .1f);
        auto m = grid(std::max(2, int(w * 14)), std::max(2, int(h * 9)), id, f.part, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{(.5f - u) * (w - .014f), .0038f, .007f + v * (h - .014f)};
            Vec3 q = f.xf.transform_point(p) + phase;
            float run = std::exp(-1.1f * (h - p.z + down));
            float dirt = saturate(wear * (.12f + run * (.25f + 1.5f * fbm(q * Vec3{8, 8, .7f}, 3)) +
                                          .55f * std::exp(-7 * p.z) + .4f * gradient_noise(q * 1.7f)));
            float edge = std::min(std::min(u, 1 - u) * w, std::min(v, 1 - v) * h);
            a.wear = saturate(dirt + .4f * wear * std::exp(-edge * 40));
            a.drip_factor = dirt;
            a.ao = 1 - .8f * dirt;
            a.color_jitter = clampf(tone + .25f - 1.2f * dirt, -1, 1);
            return p;
        });
        append_mesh(f.m, m, f.xf);
    }
    void screw(Frame f, float u, float z, bool old = false) const {
        f.rod({u, .002f, z}, {u, .009f, z}, .0115f, old ? rust : zinc, 8);
        f.rod({u, .008f, z}, {u, .015f, z}, .0065f, old ? rust : zinc, 6);
    }
    void door(Frame f, float w, float h, float tone, int id) const {
        f.box({0, .004f, h / 2}, {w - .012f, .012f, h - .012f}, black);
        auto d = f.offset(0, .024f, .012f);
        panel(d, w - .03f, h - .024f, almond, tone);
        Vec2 rib[] = {{0, 0}, {.012f, .01f}, {.012f, .02f}, {0, .03f}};
        for (float z : {.18f, h - .23f})
            d.offset(0, .003f, z).extrude(rib, w - .2f, almond, {}, tone);
        for (float z : {.14f, h / 2, h - .16f}) {
            d.box({w / 2 - .035f, .014f, z}, {.05f, .02f, .1f}, zinc, .004f);
            d.rod({w / 2 - .012f, .018f, z - .06f}, {w / 2 - .012f, .018f, z + .06f}, .0085f, zinc, 8);
        }
        for (float z : {.3f, h - .34f}) {
            auto l = d.offset(-w / 2 + .085f, .002f, z);
            l.box({0, .009f, 0}, {.058f, .018f, .13f}, black, .008f);
            l.box({.01f, .03f, .012f}, {.024f, .028f, .1f}, zinc, .006f);
        }
        for (float u : {-w / 2 + .03f, w / 2 - .03f})
            for (int k = 0; k <= 4; k++)
                screw(d, u, .03f + k * (h - .084f) / 4, (k * 7 + id) % 5 == 0 && wear > .3f);
    }
    void grille(Frame f, float w, float h) const {
        f.box({0, -.07f, h / 2}, {w, .02f, h}, black);
        int fins = int(w / .021f);
        for (int i = 0; i < fins; i++)
            f.box({((i + .5f) / fins - .5f) * w, -.045f, h / 2}, {.004f, .03f, h}, coil);
        for (float z : {.022f, h / 2, h - .022f})
            f.box({0, .004f, z}, {w, .044f, .044f}, almond, .005f);
        for (float u : {-w / 2 + .02f, 0.f, w / 2 - .02f})
            f.box({u, .004f, h / 2}, {.042f, .046f, h}, almond, .005f);
        int n = int((h / 2 - .06f) / .052f);
        for (float base : {.05f, h / 2 + .03f})
            for (int i = 0; i < n; i++)
                f.local(at(0, .002f, base + (i + .5f) * .052f) * Mat4::rotation_x(-.72f)).box({}, {w - .05f, .05f, .0035f}, almond, 0, .1f * std::sin(i * 3.f));
    }
    void beam(Frame f, float len, float h, float w) const {
        f.box({0, 0, h - .007f}, {len, w, .014f}, primer, .002f);
        f.box({0, 0, .007f}, {len, w, .014f}, primer, .002f);
        f.box({0, 0, h / 2}, {len, .011f, h - .02f}, primer, 0, -.3f);
        for (float u = -len / 2 + .3f; u < len / 2; u += .95f)
            f.box({u, 0, h / 2}, {.01f, w - .02f, h - .03f}, primer, 0, -.2f);
    }
    // Steel rails on stub posts, each sealed with a pitch pocket.
    void dunnage(Frame a, float len, float gauge) const {
        for (float v : {-gauge / 2, gauge / 2}) {
            beam(a.offset(0, v, rail - .2f), len, .2f, .14f);
            for (int i = -1; i <= 1; i++) {
                auto p = a.offset(i * (len / 2 - .42f), v, 0);
                p.cone(0, .16f, .13f, .1f, spun, 24);
                p.cone(.098f, .125f, .06f, .015f, black, 24);
                p.cone(.05f, .057f, .057f, rail - .27f, primer, 16);
                p.box({0, 0, rail - .21f}, {.2f, .2f, .016f}, primer, .003f);
                for (float s : {-1.f, 1.f})
                    p.rod({s * .076f, 0, rail - .225f}, {s * .076f, 0, rail - .165f}, .009f, rust, 6);
            }
        }
        for (int i = -1; i <= 1; i++)
            a.box({i * (len / 2 - .6f), 0, rail - .1f}, {.08f, gauge - .14f, .08f}, primer, .006f);
    }

    static constexpr float l = 4.2f, w = 2.06f, h = 1.86f;
    void packaged(Frame a, int id) {
        // Continuous base channel with lifting eyes and fork pockets.
        for (float s : {-1.f, 1.f}) {
            a.box({0, s * (w / 2 - .02f), .07f}, {l + .03f, .06f, .14f}, zinc, .006f);
            for (float u : {-1.7f, -.55f, .55f, 1.7f})
                a.box({u, s * (w / 2 + .0105f), .07f}, {.2f, .004f, .07f}, dark);
            for (float u : {-1.96f, 1.96f})
                a.local(at(u, s * (w / 2 + .012f), .075f) * Mat4::rotation_x(kHalfPi)).rim(-.006f, .036f, .014f, .012f, zinc, 16);
            a.box({s * (l / 2), 0, .07f}, {.06f, w, .14f}, zinc, .006f);
        }
        auto b = a.offset(0, 0, .14f);
        b.box({.69f, 0, h / 2}, {2.78f, w - .1f, h - .06f}, black);
        b.box({-1.38f, 0, .1f}, {1.34f, w - .2f, .2f}, zinc);
        // Compressors and receivers are visible behind the coil guards.
        for (float v : {-.34f, .34f}) {
            auto c = b.offset(-1.3f, v, .2f);
            c.cone(0, .14f, .14f, .42f, black, 24);
            c.cone(.42f, .14f, .07f, .08f, black, 24);
            c.pipe({{0, 0, .45f}, {0, 0, .8f}, {-.35f, 0, .8f}, {-.35f, 0, 1.3f}}, .02f, copper, .09f, 8);
        }
        for (float s : {-1.f, 1.f}) {
            auto f = b.local(Mat4::rotation_z(s > 0 ? 0 : kPi)).offset(0, w / 2, 0);
            grille(f.offset(-s * 1.385f, 0, .05f), 1.35f, h - .1f);
            // Control compartment, blower and filter doors, then the hood bay.
            door(f.offset(-s * .385f, 0, .02f), .62f, h - .05f, .06f, id);
            door(f.offset(s * .29f, 0, .02f), .72f, h - .05f, -.05f, id + 2);
            door(f.offset(s * 1.f, 0, .02f), .69f, h - .05f, .02f, id + 4);
            panel(f.offset(s * 1.71f, .006f, .02f), .72f, h - .05f, almond, -.04f);
            for (float u : {-2.075f, -.7f, 2.075f})
                f.box({s * u, .006f, h / 2}, {.05f, .05f, h}, almond, .006f, .08f);
            auto t = f.offset(-s * .4f, .031f, 0);
            t.box({.06f, .006f, 1.42f}, {.2f, .003f, .13f}, decal);
            for (int i = 0; i < 5; i++)
                t.box({.06f, .008f, 1.375f + i * .021f}, {i % 2 ? .15f : .17f, .002f, .006f}, black);
            t.box({.06f, .006f, 1.23f}, {.13f, .003f, .1f}, yellow);
            t.box({.06f, .008f, 1.235f}, {.05f, .002f, .05f}, black);
            f.box({s * 1.05f, .034f, 1.5f}, {.34f, .003f, .1f}, grey);
            // Economizer hood with eliminator mesh under a pitched top.
            auto e = f.offset(s * 1.71f, .01f, .52f);
            Vec2 side[] = {{0, 0}, {.52f, .02f}, {.52f, .62f}, {0, .98f}};
            for (float t : {-1.f, 1.f})
                e.offset(t * .345f, 0, 0).extrude(side, .014f, almond, {}, .05f);
            Vec2 lid[] = {{.0f, .975f}, {.56f, .595f}, {.56f, .61f}, {0, .995f}};
            e.extrude(lid, .74f, almond, {}, .12f);
            e.box({0, .54f, .575f}, {.72f, .02f, .07f}, almond, .004f);
            e.box({0, .5f, .3f}, {.68f, .008f, .54f}, black);
            for (int i = 0; i < 20; i++)
                e.box({(i - 9.5f) * .034f, .513f, .3f}, {.0035f, .006f, .56f}, zinc);
            for (int i = 0; i < 14; i++)
                e.box({0, .513f, .04f + i * .04f}, {.68f, .006f, .0035f}, zinc);
            for (float z : {.02f, .58f})
                e.box({0, .515f, z}, {.7f, .02f, .035f}, almond, .004f);
        }
        auto end = b.local(Mat4::rotation_z(kHalfPi)).offset(0, l / 2, 0);
        grille(end.offset(0, 0, .05f), w - .14f, h - .1f);
        auto out = b.local(Mat4::rotation_z(-kHalfPi)).offset(0, l / 2, 0);
        for (float u : {-.51f, .51f})
            panel(out.offset(u, 0, .02f), 1.f, h - .05f, almond, u * .1f);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f})
                b.box({s * (l / 2 - .01f), t * (w / 2 - .01f), h / 2}, {.07f, .07f, h}, almond, .008f, .05f);

        // Lid pans drain across standing ribs. Four condenser fans draw up
        // through spun venturis at the coil end.
        auto top = b.offset(0, 0, h);
        float edge[] = {-l / 2 - .03f, -.7f, .02f, .7f, l / 2 + .03f};
        for (int i = 0; i < 4; i++) {
            float c = (edge[i] + edge[i + 1]) / 2, d = edge[i + 1] - edge[i];
            top.box({c, 0, .02f}, {d - .004f, w + .08f, .07f}, almond, .008f, -.12f + .06f * i);
            auto field = grid(int(d * 14), int(w * 14), almond, units, [&](float u, float v, SurfaceAttrs &t) {
                Vec3 p{edge[i] + .01f + u * (d - .02f), (v - .5f) * (w + .05f), .0565f};
                Vec3 q = b.xf.transform_point(p) + phase;
                float dust = saturate(wear * (.3f + .9f * fbm(q * 2.6f, 4)));
                t.wear = dust;
                t.ao = 1 - .7f * dust;
                t.color_jitter = clampf(.2f - 1.1f * dust, -1, 1);
                p.z += env.snow_load * (.07f + .03f * gradient_noise(q));
                return p;
            });
            append_mesh(top.m, field, top.xf);
            if (i) top.box({edge[i], 0, .072f}, {.03f, w + .06f, .035f}, almond, .004f, .1f);
        }
        for (float u : {-1.75f, -1.05f})
            for (float v : {-.5f, .5f}) {
                auto f = top.offset(u, v, .052f);
                f.cone(0, .37f, .345f, .05f, almond, 40);
                f.box({0, 0, .024f}, {.1f, .1f, .06f}, black, .01f);
                fan(f.offset(0, 0, .02f), .335f, almond, spun);
                f.rim(.24f, .347f, .022f, .03f, almond, 40);
            }
        if (id) {
            // The gas heat section breathes through a hooded flue.
            top.offset(1.5f, .55f, .05f).cone(0, .11f, .11f, .5f, zinc, 20);
            top.offset(1.5f, .55f, .5f).cone(0, .19f, .19f, .03f, zinc, 20);
            top.offset(1.5f, .55f, .53f).cone(0, .19f, .03f, .1f, zinc, 20);
        }
        // Trapped condensate line drains onto a splash block.
        auto c = a.as(gas).offset(.55f, w / 2 + .02f, 0);
        c.pipe({{0, -.06f, .2f}, {0, .1f, .2f}, {0, .1f, -.12f}, {.17f, .1f, -.12f}, {.17f, .1f, .06f}, {.34f, .1f, .06f}, {.34f, .1f, -.44f}, {.34f, .3f, -.44f}},
               .021f, pvc, .045f);
        c.rod({.17f, .1f, .05f}, {.17f, .1f, .16f}, .021f, pvc);
        c.box({.34f, .42f, -.49f}, {.26f, .42f, .05f}, concrete, .012f);
    }

    // Rectangular duct on filleted centreline. The section keeps its width
    // across horizontal bends and rolls with vertical drops.
    void duct(Frame f, std::span<const Vec3> pts, float dw, float dh, float bend, MaterialId id) {
        struct Ring {
            Vec3 p, side, up;
        };
        std::vector<Vec3> path{pts.front()};
        for (size_t i = 1; i + 1 < pts.size(); i++) {
            Vec3 a = normalize(pts[i - 1] - pts[i]), b = normalize(pts[i + 1] - pts[i]);
            Vec3 c = pts[i] + (a + b) * bend;
            for (int k = 0; k <= 8; k++) {
                float t = kHalfPi * k / 8;
                path.push_back(c - b * (bend * std::cos(t)) - a * (bend * std::sin(t)));
            }
        }
        path.push_back(pts.back());
        std::vector<Ring> rings;
        Vec3 up = Z;
        for (size_t i = 0; i < path.size(); i++) {
            Vec3 d = normalize(path[std::min(i + 1, path.size() - 1)] - path[i ? i - 1 : 0]);
            up = normalize(up - d * dot(up, d));
            rings.push_back({path[i], cross(d, up), up});
        }
        auto corner = [&](const Ring &r, int k, float grow = 0) {
            float s = k == 1 || k == 2 ? 1 : -1, t = k > 1 ? 1 : -1;
            return r.p + r.side * (s * (dw / 2 + grow)) + r.up * (t * (dh / 2 + grow));
        };
        float travelled = 0;
        for (size_t i = 0; i + 1 < rings.size(); i++) {
            float len = length(rings[i + 1].p - rings[i].p);
            for (int k = 0; k < 4; k++) {
                int n = (k + 1) % 4;
                Vec3 q[] = {corner(rings[i], k), corner(rings[i], n), corner(rings[i + 1], n), corner(rings[i + 1], k)};
                // Cross-broken sheet: pillowed quarters stop the panels drumming.
                Vec3 mid = (q[0] + q[1] + q[2] + q[3]) * .25f, out = normalize(cross(q[1] - q[0], q[3] - q[0]));
                float tone = .12f * gradient_noise(phase + mid * 2.3f) + (k == 0 ? -.3f : 0);
                bool broken = len > .4f;
                if (!broken) {
                    f.poly(q, id, tone);
                    continue;
                }
                mid += out * .012f;
                for (int e = 0; e < 4; e++) {
                    Vec3 t[] = {q[e], q[(e + 1) % 4], mid};
                    f.poly(t, id, tone + .02f * e);
                }
            }
            // Transverse flanges every metre and at both ends of a fitting.
            if (len > .3f || i == 0) {
                int n = std::max(1, int(std::round(len / 1.05f)));
                Vec3 d = normalize(rings[i + 1].p - rings[i].p);
                for (int j = 0; j <= n; j++) {
                    Ring r = rings[i];
                    r.p = r.p + d * (len * j / n);
                    auto g = f.local(Mat4::from_basis(d, r.side * -1.f, r.up, r.p));
                    for (float s : {-1.f, 1.f}) {
                        g.box({0, s * (dw / 2 + .012f), 0}, {.045f, .03f, dh + .06f}, zinc, .003f);
                        g.box({0, 0, s * (dh / 2 + .012f)}, {.045f, dw + .06f, .03f}, zinc, .003f);
                        for (float e : {-1.f, 1.f})
                            g.rod({-.035f, s * (dw / 2 + .012f), e * dh / 2}, {.035f, s * (dw / 2 + .012f), e * dh / 2}, .008f, travelled > 1 ? rust : zinc, 6);
                    }
                }
            }
            travelled += len;
        }
    }
    void trestle(Frame f, float span, float height) const {
        for (float s : {-1.f, 1.f}) {
            f.box({0, s * span / 2, .04f}, {.36f, .2f, .08f}, black, .012f);
            f.box({0, s * span / 2, .085f}, {.3f, .05f, .02f}, zinc);
            f.box({0, s * span / 2, height / 2 + .04f}, {.041f, .041f, height - .02f}, zinc, .003f);
            for (float z = .16f; z < height - .06f; z += .05f)
                f.box({.0212f, s * span / 2, z}, {.001f, .014f, .028f}, dark);
        }
        f.box({0, 0, height}, {.041f, span + .16f, .041f}, zinc, .003f);
    }
    void curb(Frame f, float s, float t, float high) const {
        Vec2 cant[] = {{0, 0}, {.09f, 0}, {.01f, .09f}, {0, .09f}};
        for (int i = 0; i < 4; i++) {
            bool e = i % 2;
            f.as(cover).local(Mat4::rotation_z(i * kHalfPi)).offset(0, (e ? s : t) / 2, 0).extrude(cant, e ? t : s, ply, {1, 1}, -.4f);
        }
        f.as(cover).box({0, 0, high / 2}, {s, t, high}, ply, .008f, -.2f);
        f.box({0, 0, high + .012f}, {s + .05f, t + .05f, .055f}, spun, .006f);
    }

    void ductwork() {
        auto a = group("Supply and return ducts", ducts, at(0, 0, deck));
        float ax = -2.2f + l / 2 + .03f, z = rail + .78f;
        // Front unit: supply turns behind the fans and drops through a curb.
        Vec3 s1[] = {{ax, 1.28f, z}, {1.45f, 1.28f, z}, {1.45f, -.08f, z}};
        duct(a, s1, .74f, .56f, .52f, lagging);
        Vec3 drop1[] = {{1.45f, -.08f, z}, {1.45f, -.52f, z}, {1.45f, -.52f, .14f}};
        duct(a, drop1, .74f, .56f, .4f, lagging);
        curb(a.offset(1.45f, -.52f, 0), .96f, .78f, .2f);
        Vec3 r1[] = {{ax, 2.14f, z + .06f}, {.62f, 2.14f, z + .06f}, {.62f, 2.14f, .14f}};
        duct(a, r1, .7f, .62f, .5f, zinc);
        curb(a.offset(.62f, 2.14f, 0), .84f, .92f, .2f);
        // Rear unit: insulated trunk crosses to the far riser.
        Vec3 s2[] = {{ax, -2.14f, z}, {3.7f, -2.14f, z}, {3.7f, -2.14f, .14f}};
        duct(a, s2, .78f, .6f, .56f, lagging);
        curb(a.offset(3.7f, -2.14f, 0), .82f, 1.f, .2f);
        Vec3 r2[] = {{ax, -1.3f, z + .06f}, {.42f, -1.3f, z + .06f}, {.42f, -1.3f, .14f}};
        duct(a, r2, .62f, .62f, .46f, zinc);
        curb(a.offset(.42f, -1.3f, 0), .84f, .84f, .2f);
        for (float u : {1.05f, 2.6f})
            trestle(a.offset(u, -2.14f, 0), 1.02f, z - .34f);
        trestle(a.local(at(1.45f, .42f, 0) * Mat4::rotation_z(kHalfPi)), .98f, z - .32f);
        // Canvas isolators separate vibration at every unit collar.
        for (auto [v, dw, dh, e] : {std::tuple{1.28f, .74f, .56f, 0.f}, {2.14f, .7f, .62f, .06f}, {-2.14f, .78f, .6f, 0.f}, {-1.3f, .62f, .62f, .06f}})
            a.box({ax + .09f, v, z + e}, {.1f, dw + .012f, dh + .012f}, black, .012f);
        // Splitter damper operators and test ports.
        for (float u : {1.6f, 2.9f}) {
            a.rod({u, -1.75f, z}, {u, -1.7f, z}, .035f, zinc, 12);
            a.box({u, -1.7f, z + .05f}, {.03f, .012f, .16f}, yellow, .003f);
        }
    }

    // Spun-dome upblast unit: the motor sits under a cap above the windband.
    void upblast(Frame a, float r) {
        float k = r / .5f;
        curb(a, 1.25f * r + .1f, 1.25f * r + .1f, .3f);
        auto f = a.offset(0, 0, .34f);
        auto turned = [&](std::span<const Vec2> s, MaterialId id) {
            auto m = grid(48, int(s.size()) - 1, id, fans, [&](float u, float v, SurfaceAttrs &t) {
                auto p = s[int(std::round(v * (s.size() - 1)))];
                float phi = kTwoPi * u;
                t.wear = wear * (.4f + .5f * gradient_noise(phase + Vec3{phi * 2, p.y * 3, 0}));
                return Vec3{p.x * k * std::cos(phi), p.x * k * std::sin(phi), p.y * k};
            });
            append_mesh(f.m, m, f.xf);
        };
        Vec2 base[] = {{.4f, 0}, {.4f, .03f}, {.33f, .07f}, {.3f, .16f}, {.3f, .2f}};
        turned(base, spun);
        f.cone(.1f * k, .27f * k, .27f * k, .14f * k, black, 32);
        for (int i = 0; i < 16; i++)
            f.local(Mat4::rotation_z(i * kTwoPi / 16) * at(.31f * k, 0, .19f * k) * Mat4::rotation_z(.7f)).box({}, {.1f * k, .006f, .12f * k}, spun);
        Vec2 band[] = {{.37f, .15f}, {.43f, .16f}, {.49f, .22f}, {.515f, .32f}, {.5f, .42f}, {.485f, .47f}, {.5f, .485f}, {.485f, .49f}, {.47f, .47f}, {.49f, .33f}, {.46f, .23f}, {.37f, .165f}};
        turned(band, spun);
        Vec2 cap[] = {{.36f, .28f}, {.37f, .3f}, {.36f, .46f}, {.33f, .55f}, {.25f, .61f}, {.12f, .64f}, {.001f, .645f}};
        turned(cap, spun);
        f.cone(.27f * k, .35f * k, .35f * k, .01f, black, 32);
        for (int i = 0; i < 4; i++) {
            auto s = f.local(Mat4::rotation_z(i * kHalfPi + .4f));
            s.box({.42f * k, 0, .38f * k}, {.12f * k, .02f, .03f}, zinc);
            s.rod({.3f * k, 0, .575f * k}, {.3f * k, 0, .6f * k}, .012f, zinc, 6);
        }
        f.rod({0, 0, .64f * k}, {0, 0, .665f * k}, .03f, zinc, 8);
        f.as(power).pipe({{.3f * k, .1f, .5f * k}, {.62f * k, .13f, .5f * k}, {.62f * k, .13f, -.28f}, {.62f * k, .4f, -.28f}}, .012f, black, .07f, 8);
    }

    // Belt-driven utility set with a volute scroll and vertical stack.
    void utilitySet(Frame a) {
        for (float v : {-.34f, .34f}) {
            a.box({0, v, .07f}, {1.5f, .13f, .14f}, timber, .008f);
            beam(a.offset(0, v, .14f), 1.45f, .1f, .08f);
            for (float u : {-.55f, .55f}) {
                a.offset(u, v, .24f).cone(0, .045f, .045f, .07f, black, 14);
                a.offset(u, v, .24f).cone(.07f, .06f, .06f, .01f, zinc, 14);
            }
        }
        auto f = a.offset(-.22f, 0, .33f);
        f.box({.2f, 0, .015f}, {1.4f, .8f, .03f}, grey, .004f);
        Vec3 hub{0, 0, .52f};
        std::vector<Vec3> rim;
        for (int i = 0; i <= 40; i++) {
            float p = 1.5f * kPi * i / 40, r = .29f + .17f * i / 40;
            rim.push_back(hub + Vec3{r * std::cos(p), 0, r * std::sin(p)});
        }
        rim.push_back({.46f, 0, .06f});
        rim.push_back({.46f, 0, .52f});
        for (size_t i = 0; i + 1 < rim.size() - 1; i++) {
            Vec3 p = rim[i], q = rim[i + 1], d = Y * .23f;
            Vec3 strip[] = {p - d, q - d, q + d, p + d};
            f.poly(strip, grey, .05f * std::sin(i * 2.f));
            Vec3 front[] = {hub + d, q + d, p + d}, back[] = {hub - d, p - d, q - d};
            f.poly(front, grey, .1f);
            f.poly(back, grey, -.1f);
            f.rod(p + d, q + d, .01f, grey, 6);
            f.rod(p - d, q - d, .01f, grey, 6);
        }
        auto inlet = f.local(at(0, .23f, .52f) * Mat4::rotation_x(-kHalfPi));
        inlet.rim(0, .22f, .015f, .09f, grey, 32);
        inlet.cone(.02f, .2f, .2f, .005f, dark, 32);
        for (int i = 1; i < 5; i++)
            inlet.rim(.085f, .05f * i, .004f, .005f, zinc, 24);
        f.box({.38f, 0, .62f}, {.3f, .46f, .22f}, grey, .008f);
        f.box({.38f, 0, .745f}, {.4f, .56f, .03f}, zinc, .004f);
        auto s = f.offset(.38f, 0, .76f);
        s.cone(0, .2f, .17f, .16f, spun, 28);
        s.cone(.16f, .17f, .17f, .62f, spun, 28);
        s.cone(.74f, .19f, .19f, .03f, spun, 28);
        s.cone(.78f, .155f, .155f, .004f, dark, 28);
        auto m = f.local(at(.72f, -.1f, .2f) * Mat4::rotation_x(kHalfPi));
        m.cone(-.02f, .13f, .13f, .3f, grey, 24);
        for (int i = 0; i < 16; i++)
            m.local(Mat4::rotation_z(i * kTwoPi / 16)).box({.135f, 0, .13f}, {.02f, .006f, .26f}, grey);
        f.box({.72f, -.02f, .06f}, {.24f, .3f, .08f}, grey);
        // The belt guard bridges motor and shaft.
        f.local(at(.36f, -.33f, .37f) * Mat4::rotation_y(.42f)).box({}, {1.02f, .1f, .32f}, yellow, .04f);
        f.box({0, -.27f, .3f}, {.12f, .1f, .56f}, grey);
    }

    void electrical() {
        auto a = group("Power rack, conduit and gas train", power, at(0, 0, deck));
        // Free-standing strut rack faces the walkway.
        auto r = a.offset(2.62f, .72f, 0);
        for (float u : {-.62f, .62f}) {
            r.box({u, 0, .72f}, {.041f, .041f, 1.44f}, zinc, .003f);
            r.box({u, 0, .035f}, {.16f, .5f, .07f}, black, .01f);
            r.rod({u, -.02f, .95f}, {u, -.34f, .08f}, .014f, zinc, 8);
        }
        for (float z : {.62f, 1.3f})
            r.box({0, .025f, z}, {1.42f, .041f, .041f}, zinc, .003f);
        float bx[] = {-.42f, 0, .43f}, bw[] = {.34f, .34f, .4f}, bh[] = {.62f, .62f, .84f};
        for (int i = 0; i < 3; i++) {
            auto b = r.offset(bx[i], .13f, .97f);
            b.box({0, 0, 0}, {bw[i], .19f, bh[i]}, grey, .01f, i * .07f);
            b.box({0, .1f, 0}, {bw[i] - .03f, .016f, bh[i] - .03f}, grey, .008f, .15f);
            b.box({bw[i] / 2 + .012f, .03f, .08f}, {.02f, .05f, .1f}, zinc, .004f);
            b.box({bw[i] / 2 + .03f, .05f, .13f}, {.025f, .035f, .15f}, i == 2 ? grey : red, .008f);
            b.box({0, .11f, .1f}, {.15f, .003f, .07f}, i == 2 ? yellow : decal);
            b.box({0, .11f, -.05f}, {.11f, .003f, .03f}, black);
            b.box({0, .11f, -bh[i] / 2 + .06f}, {.03f, .012f, .05f}, zinc, .004f);
            for (float u : {-.07f, .05f})
                b.rod({u, -.02f, -bh[i] / 2 - .03f}, {u, -.02f, -bh[i] / 2 + .01f}, .028f, zinc, 10);
        }
        // Three parallel feeders leave the rack, cross on sleepers, and rise
        // into the control compartments.
        float cy = 3.02f;
        auto run = [&](std::initializer_list<Vec3> p, float d, MaterialId id = zinc) { a.pipe(p, d, id, .13f, 12); };
        run({{2.15f, .83f, .64f}, {2.15f, .83f, .15f}, {2.15f, cy, .15f}, {-1.98f, cy, .15f}, {-1.98f, 2.78f, .15f}, {-1.98f, 2.78f, .9f}, {-1.98f, 2.6f, .9f}}, .027f);
        run({{2.27f, .83f, .64f}, {2.27f, .83f, .15f}, {2.27f, cy + .09f, .15f}, {-2.12f, cy + .09f, .15f}, {-2.12f, 2.78f, .15f}, {-2.12f, 2.78f, 1.05f}, {-2.12f, 2.6f, 1.05f}}, .02f);
        run({{2.57f, .83f, .64f}, {2.57f, .83f, .15f}, {2.57f, .02f, .15f}, {-2.7f, .02f, .15f}, {-2.7f, -.42f, .15f}, {-2.7f, -.42f, .95f}, {-2.7f, -.62f, .95f}}, .027f);
        run({{3.0f, .83f, .52f}, {3.0f, .83f, .15f}, {3.0f, .3f, .15f}, {4.35f, .3f, .15f}, {4.35f, -.5f, .15f}}, .02f);
        auto block = [&](float u, float v, float span, bool across) {
            auto b = a.local(at(u, v, 0) * Mat4::rotation_z(across ? kHalfPi : 0));
            Vec2 s[] = {{-.09f, 0}, {.09f, 0}, {.06f, .09f}, {-.06f, .09f}};
            b.extrude(s, span, black);
            b.box({0, 0, .1f}, {span - .02f, .041f, .022f}, zinc);
        };
        for (float u = -1.7f; u < 2; u += .88f)
            block(u, cy + .045f, .3f, true);
        for (float u = -2.4f; u < 2.4f; u += 1.15f)
            block(u, .09f, .44f, true);
        for (float v : {1.5f, 2.4f})
            block(2.21f, v, .3f, false);
        for (Vec3 p : {Vec3{0, cy + .045f, .15f}, Vec3{-.4f, .02f, .15f}}) {
            a.box(p, {.24f, .24f, .13f}, zinc, .008f, -.2f);
            a.box(p + Z * .068f, {.25f, .25f, .008f}, zinc);
        }
        // Yellow gas main with a cock, union and drip leg at each burner.
        auto g = a.as(gas);
        g.pipe({{4.7f, .17f, .16f}, {-.02f, .17f, .16f}}, .032f, yellow, .1f, 12);
        for (float s : {-1.f, 1.f}) {
            float v = s > 0 ? .42f : -.48f, u = s > 0 ? -.05f : -.4f;
            g.pipe({{u, .17f, .16f}, {u, v, .16f}, {u, v, .92f}, {u, v + s * .22f, .92f}}, .024f, yellow, .06f, 12);
            g.rod({u, v, .03f}, {u, v, .17f}, .024f, yellow);
            g.box({u, v, .55f}, {.06f, .06f, .09f}, copper, .012f);
            g.box({u + .06f, v, .55f}, {.11f, .018f, .022f}, red, .004f);
            g.offset(u, v, .72f).cone(0, .04f, .04f, .05f, primer, 8);
            g.offset(u, v + s * .1f, .87f).cone(0, .075f, .075f, .1f, grey, 20);
        }
        for (float u : {.8f, 3.6f, 4.45f})
            block(u, .17f, .22f, true);
    }

    void roofing() {
        auto a = group("Roof pad", slab);
        a.box({0, 0, -.16f}, {2 * x, 2 * y, .54f}, concrete, .012f);
        for (int s = 0; s < 4; s++) {
            bool e = s % 2;
            auto f = a.local(Mat4::rotation_z(-s * kHalfPi) * at(0, e ? x : y, 0));
            float len = e ? 2 * y : 2 * x;
            Vec2 edge[] = {{.044f, -.02f}, {.044f, .2f}, {0, .24f}, {-.17f, .17f}, {-.17f, .1f}, {.02f, .1f}, {.02f, -.02f}};
            for (int i = 0; i < 3; i++)
                f.offset(((i + .5f) / 3 - .5f) * len, 0, 0).extrude(edge, len / 3 - .004f, spun, {i == 0 ? 1.f : 0.f, i == 2 ? 1.f : 0.f}, .1f * i - .1f);
        }
        auto c = a.as(cover);
        membrane(c.offset(0, 0, deck + .004f), {-x + .14f, -y + .14f}, {x - .14f, y - .14f}, ply, 20, 1.83f);
        // Hot-air patches around penetrations and at past repairs.
        for (int i = 0; i < 11; i++) {
            Rng r(seed.child("patch", i));
            float u = r.range(-x + .7f, x - .7f), v = r.range(-y + .5f, y - .5f), s = r.range(.18f, .42f), t = r.range(.18f, .5f);
            c.local(at(u, v, deck + .009f) * Mat4::rotation_z(r.range(-.15f, .15f))).box({}, {s, t, .006f}, ply, .002f, i % 3 ? .35f : -.5f);
        }
        for (float u = 4.62f; u > -4.3f; u -= .79f)
            if (std::abs(u) < x - .5f) c.box({u, 3.5f, deck + .018f}, {.77f, .56f, .014f}, tread, .004f, .25f * std::sin(u * 11));
        for (float v = 2.8f; v > -3.4f; v -= .79f)
            c.box({4.62f - .1f, v, deck + .018f}, {.56f, .77f, .014f}, tread, .004f, .25f * std::sin(v * 11));
        // Drain with a cast dome strainer at the low point, plus vent stacks.
        auto d = a.offset(-4.45f, -3.35f, deck);
        d.cone(.004f, .24f, .22f, .02f, black, 28);
        for (int i = 0; i < 12; i++) {
            auto s = d.local(Mat4::rotation_z(i * kTwoPi / 12));
            s.pipe({{.13f, 0, .02f}, {.12f, 0, .11f}, {0, 0, .15f}}, .007f, primer, .03f, 6);
        }
        for (Vec2 p : {Vec2{4.0f, -3.4f}, Vec2{-4.5f, .1f}, Vec2{2.5f, -.9f}}) {
            auto v = a.offset(p.x, p.y, deck);
            v.cone(0, .15f, .07f, .14f, ply, 20);
            v.cone(.05f, .054f, .054f, .46f, p.x > 0 ? pvc : zinc, 16);
            v.cone(.2f, .064f, .064f, .018f, zinc, 16);
        }
        // Debris gathers against the upwind side of curbs.
        for (int i = 0; i < 150; i++) {
            Rng r(seed.child("grit", i));
            float u = r.range(-x + .2f, x - .2f), v = -y + .2f + std::abs(r.normal(0, .5f)), s = r.range(.004f, .016f);
            c.local(at(u, v, deck + .01f) * Mat4::rotation_z(i * 1.3f)).box({}, {s * 2, s, s * .6f}, i % 3 ? concrete : timber, 0, .3f * std::sin(i * 5.f));
        }
    }

    void rails() {
        auto a = group("Perimeter guardrail", guard, at(0, 0, deck));
        float gx = x - .24f, gy = y - .2f;
        auto post = [&](Vec3 p) {
            a.box(p + Z * .015f, {.24f, .24f, .022f}, yellow, .004f, -.2f);
            a.rod(p + Z * .02f, p + Z * 1.08f, .024f, yellow, 12);
            a.offset(p.x, p.y, 0).cone(.026f, .036f, .036f, .07f, yellow, 12);
            for (float s : {-1.f, 1.f})
                a.rod(p + Vec3{s * .085f, s * .085f, .02f}, p + Vec3{s * .085f, s * .085f, .045f}, .011f, rust, 6);
        };
        for (int s = 0; s < 4; s++) {
            bool e = s % 2;
            float half = e ? gy : gx;
            auto world = [&](float t) {
                return e ? Vec3{s == 1 ? gx : -gx, t, 0} : Vec3{t, s ? -gy : gy, 0};
            };
            int n = int(std::round(2 * half / 1.65f));
            for (int i = 0; i < n; i++) {
                float t0 = -half + 2 * half * i / n, t1 = -half + 2 * half * (i + 1) / n;
                post(world(t0));
                bool gate = s == 0 && i == n - 1;
                if (gate) {
                    // Spring-hinged gate stands slightly ajar.
                    auto g = a.local(Mat4::translation(world(t1)) * Mat4::rotation_z(-.35f));
                    for (float z : {.5f, 1.05f})
                        g.rod({-.06f, 0, z}, {-(t1 - t0) + .08f, 0, z}, .021f, yellow, 12);
                    g.rod({-(t1 - t0) + .08f, 0, .5f}, {-(t1 - t0) + .08f, 0, 1.05f}, .021f, yellow, 12);
                    for (float z : {.5f, 1.05f})
                        g.box({-.05f, 0, z}, {.09f, .07f, .1f}, zinc, .01f);
                    continue;
                }
                // Lost clamps let a rail drop at one end in high wind.
                Rng gust(seed.child("gust", s).child(i));
                float drop = gust.chance(.45f * env.wind_damage) ? gust.range(.3f, .5f) : 0;
                for (float z : {.54f, 1.07f})
                    a.rod(world(t0) + Z * z, world(t1) + Z * (z - drop), .021f, yellow, 12);
                for (float z : {.54f, 1.07f})
                    a.rod(world(t0) + Z * (z - .035f), world(t0) + Z * (z + .035f), .031f, yellow, 12);
            }
        }
    }

    void site() {
        CutoutVolume pad;
        pad.half_extents = {x + .5f, y + .5f, .6f};
        pad.blend_width = 1.5f;
        pad.surface_material = mat_id(B::GravelRoad);
        asset.cutouts.push_back(pad);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 30;
        hint.slope_deg = .2f;
        hint.relief_amplitude = .05f;
        hint.ground_material = mat_id(B::GravelRoad);
        hint.accent_material = mat_id(B::GravelRoad);
        hint.scatter_grass = false;
        hint.preferred_target_z = 1.25f;
        hint.preferred_camera_dist = 13;
    }
    // Low spots collect silt as nested tide lines. Snow thickens toward the
    // parapets, which break the wind.
    void membrane(Frame a, Vec2 lo, Vec2 hi, MaterialId id, float res, float roll) {
        struct Pool {
            Vec2 c, r;
        };
        float w = hi.x - lo.x, d = hi.y - lo.y;
        std::vector<Pool> pools(std::max(4, int(w * d / 34)));
        for (size_t i = 0; i < pools.size(); i++) {
            Rng r(seed.child("pond", i));
            float cx = r.range(lo.x, hi.x), cy = r.range(lo.y, hi.y);
            float rx = r.range(.5f, 1.9f), ry = r.range(.35f, 1.3f);
            pools[i] = {{cx, cy}, {rx, ry}};
        }
        int rolls = std::max(1, int(std::round(w / roll)));
        float step = w / rolls;
        for (int k = 0; k < rolls; k++) {
            float tone = Rng(seed.child("roll", k)).range(-.3f, .16f), left = lo.x + k * step;
            auto m = grid(std::max(2, int(step * res)), int(d * res), id, a.part,
                          [&](float u, float v, SurfaceAttrs &t) {
                              Vec3 p{left + u * step, lo.y + v * d, 0};
                              float edge = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y});
                              float n = fbm(phase + p * 1.7f, 4), silt = 0;
                              for (auto &b : pools) {
                                  float q = std::hypot((p.x - b.c.x) / b.r.x, (p.y - b.c.y) / b.r.y) + .34f * n;
                                  float ring = 1 - smoothstep(.02f, .15f, std::abs(q - 1));
                                  silt = std::max(silt, .4f * (1 - smoothstep(.75f, 1.05f, q)) + .5f * ring);
                              }
                              float dirt = saturate(wear * (1.1f * silt + .8f * std::exp(-edge * 3) + .7f * n));
                              t.color_jitter = clampf(tone + .5f * n - 1.2f * dirt, -1, 1);
                              t.wear = dirt;
                              t.moisture = silt * env.moisture;
                              p.z = .004f * n + env.snow_load * (.09f + .05f * n + .16f * std::exp(-edge * 1.8f));
                              return p;
                          });
            append_mesh(a.m, m, a.xf);
            if (k) a.box({left, lo.y + d / 2, .004f}, {.09f, d, .008f}, id, 0, tone - .35f);
        }
    }
    void fan(Frame a, float r, MaterialId shell, MaterialId blade) {
        a.rim(0, r, .02f, .24f, shell);
        a.cone(.01f, r - .02f, r - .02f, .01f, dark);
        a.cone(.02f, .19f * r, .19f * r, .16f, shell, 16);
        for (int i = 0; i < 6; i++) {
            auto b = grid(5, 3, blade, a.part, [&](float u, float v, SurfaceAttrs &) {
                float s = r * (.19f + .74f * u), t = (v - .5f) * (.3f + .12f * u) * r;
                return Vec3{s, t + .1f * r * u * u, .11f + (v - .5f) * .1f};
            });
            append_mesh(a.m, b, a.xf * Mat4::rotation_z(kTwoPi * i / 6));
        }
        for (int i = 1; i <= 5; i++)
            a.rim(.235f, r * i / 5.2f, .007f, .008f, shell, 28);
        for (int i = 0; i < 4; i++) {
            float phi = kPi * i / 4;
            Vec3 e{std::cos(phi) * r, std::sin(phi) * r, .236f};
            a.rod({-e.x, -e.y, e.z}, e, .006f, shell, 6);
        }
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
        asset.meshes.reserve(16);
        roofing();
        for (int i = 0; i < 2; i++) {
            auto a = group(i ? "Rear packaged unit" : "Front packaged unit", steel, at(-2.2f, i ? -1.7f : 1.7f, deck));
            dunnage(a, l + .36f, w - .3f);
            packaged(a.as(units).offset(0, 0, rail), i);
        }
        ductwork();
        auto f = group("Exhaust fans", fans, at(0, 0, deck));
        upblast(f.offset(3.45f, 2.35f, 0), .52f);
        upblast(f.offset(2.75f, -3.28f, 0), .36f);
        utilitySet(f.offset(3.55f, -.95f, 0));
        electrical();
        rails();
        site();
        seal([](Vec3) { return false; });
        asset.estimated_mass_kg = 4. * x * y * 410 + 2 * 1950 + 1600;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "rooftop_hvac_mechanical_penthouse";
    asset.category = "structure.mechanical";
    Penthouse{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("rooftop_hvac_mechanical_penthouse", "structure.mechanical",
                    "Rooftop mechanical cluster with packaged units, exhaust fans, ductwork and guardrails on dunnage",
                    generate)
