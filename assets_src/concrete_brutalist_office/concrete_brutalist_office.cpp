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
constexpr Vec3 Z{0, 0, 1};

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

constexpr float board = .148f, storey = 3.35f, first = 4.3f, plinth = .45f;

struct Brutalist {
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

    MaterialId lawn() {
        float straw = saturate(.25f + 1.9f * std::abs(env.season - .42f) - .3f * env.moisture);
        auto m = asset.custom_materials.get(finish(mat_id(B::SierraSoil), "mown_turf",
                                                   lerp({.046f, .076f, .024f}, {.17f, .135f, .062f}, straw),
                                                   lerpf(.46f, .3f, straw), .92f));
        m.micro_detail = D::FoliageNeedle;
        return asset.custom_materials.set_material(m);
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

    float x = .5f * clampf(params.get_float("width", 26), 18, 48);
    float y = .5f * clampf(params.get_float("depth", 18), 14, 36);
    int upper = int(clampf(params.get_float("stories", 5), 2, 9)) - 1;
    float deck = plinth + first + upper * storey;
    float top = deck + 1.25f;
    float corner = 1.35f;  // Board-formed corner pier
    float shaft = 2.75f;   // Half width of the stair towers on the short elevations
    float ex = x - 1.05f;  // Fin line there, behind the projecting towers

    PartId base = asset.register_part("Plinth, slabs and footing", "building.foundation");
    PartId frame = asset.register_part("Board-formed structure", "building.wall");
    PartId fins = asset.register_part("Precast sun-shading fins", "building.facade");
    PartId sash = asset.register_part("Bronze ribbon windows", "building.window_frame");
    PartId panes = asset.register_part("Tinted glazing", "building.glass");
    PartId rooms = asset.register_part("Office interior", "building.interior");
    PartId entry = asset.register_part("Entrance", "building.door");
    PartId cover = asset.register_part("Roof membrane and flashing", "building.roof");
    PartId plant = asset.register_part("Roof plant", "building.hvac");
    PartId lights = asset.register_part("Skylights", "building.skylight");
    PartId access = asset.register_part("Roof ladders and rails", "building.ladder");
    PartId plaza = asset.register_part("Concrete terrace", "ground.sidewalk");
    PartId verge = asset.register_part("Lawn and planting", "vegetation.grass");

    MaterialId poured() {
        auto m = asset.custom_materials.get(finish(cast, "board_formed", {.232f, .21f, .173f}, .27f, .84f));
        m.bump_scale = 24;
        m.bump_strength = .2f;
        return asset.custom_materials.set_material(m);
    }
    MaterialId rough = poured();
    MaterialId precast = finish(cast, "exposed_aggregate", {.285f, .257f, .21f}, .32f, .82f);
    MaterialId bronze = finish(zinc, "bronze_anodized", {.062f, .046f, .034f}, .09f, .37f);
    MaterialId white = finish(dark, "interior_plaster", {.56f, .54f, .48f}, .6f, .85f);
    MaterialId blind = finish(dark, "venetian_slats", {.46f, .43f, .36f}, .52f, .6f);
    MaterialId carpet = finish(dark, "contract_carpet", {.11f, .066f, .04f}, .2f, .95f);
    MaterialId enamel = finish(mat_id(B::StandingSeamSteel), "plant_enamel", {.4f, .39f, .345f}, .44f, .5f);
    MaterialId rubber = finish(dark, "neoprene", {.05f, .048f, .044f}, .065f, .88f);
    MaterialId pad = finish(dark, "walkway_pad", {.19f, .183f, .17f}, .2f, .9f);
    MaterialId yellow = finish(mat_id(B::StandingSeamSteel), "safety_yellow", {.62f, .34f, .03f}, .6f, .5f);
    MaterialId ply = sheet("granulated_cap_sheet", {.112f, .108f, .1f}, .135f, .92f);
    MaterialId tinted = glazing("bronze_tint", {.56f, .51f, .42f}, .45f, 1.62f);
    MaterialId acrylic = glazing("milky_acrylic", {.7f, .72f, .7f}, .7f, 1.49f);
    MaterialId turf = lawn();

    Mat4 side(int i) const { return Mat4::rotation_z(-i * kHalfPi) * at(0, i % 2 ? ex : y, 0); }
    float half(int i) const { return i % 2 ? y : ex; }

    // Rain runs off sills in narrow tongues and leaves pale lime between them.
    float wash(Vec3 p, float down) const {
        float tongues = fbm(phase + p * Vec3{4.3f, 4.3f, .32f}, 4);
        float broad = gradient_noise(phase + p * .37f);
        return saturate(wear * (std::exp(-.75f * down) * (.5f + 2.1f * tongues) + .2f + .5f * broad));
    }
    void stain(SurfaceAttrs &a, Vec3 p, float down) const {
        float w = wash(p, down);
        a.wear = w;
        a.drip_factor = w;
        a.ao = 1 - .85f * w;
        a.moisture = .4f * w * env.moisture;
        a.color_jitter = clampf(.42f - 1.7f * w, -1, 1);
    }

    // One lift per board. The offset face of every plank casts its own line.
    void boards(Frame f, Seed key, float w, float z0, float z1, float crest) const {
        int n = std::max(1, int(std::round((z1 - z0) / board))), nx = std::max(2, int(w * 5));
        float h = (z1 - z0) / n;
        Vec3 origin = f.xf.transform_point({});
        f.box({0, -.16f, (z0 + z1) / 2}, {w - .03f, .26f, z1 - z0}, rough, 0, -.6f);
        for (int j = 0; j < n; j++) {
            Rng r(key.child("board", j));
            float d = r.range(-.007f, .009f), tone = r.range(-.26f, .26f), z = z0 + j * h;
            if (r.chance(.07f)) d -= .012f;
            Vec2 lip[] = {{-.03f, z}, {d, z + .004f}, {d, z + h - .004f}, {-.03f, z + h}};
            for (int k = 0; k < 3; k++) {
                auto strip = grid(nx, 1, rough, f.part, [&](float u, float v, SurfaceAttrs &a) {
                    Vec2 q = lip[k] * (1 - v) + lip[k + 1] * v;
                    Vec3 p{(.5f - u) * w, q.x, q.y};
                    stain(a, f.xf.transform_point(p) + origin * .1f, crest - q.y);
                    a.color_jitter = clampf(a.color_jitter + tone - (k == 1 ? 0 : .5f), -1, 1);
                    return p;
                });
                append_mesh(f.m, strip, f.xf);
            }
            if (j % 8 == 4)
                for (float u = -w / 2 + .32f; u < w / 2 - .2f; u += 1.22f)
                    f.rod({u, -.02f, z + h / 2}, {u, d + .0015f, z + h / 2}, .021f, dark, 10);
        }
    }
    // Freestanding pier whose face kicks outward to pick up the cantilever.
    void pier(Frame f, Seed key, float w, float back, float foot, float head, float z0, float bend, float z1) const {
        int n = int(std::round((z1 - z0) / board));
        auto face = [&](float z) { return z < bend ? foot : lerpf(foot, head, (z - bend) / (z1 - bend)); };
        for (int j = 0; j < n; j++) {
            Rng r(key.child("lift", j));
            float a = lerpf(z0, z1, float(j) / n), b = lerpf(z0, z1, float(j + 1) / n);
            float e = r.range(-.006f, .009f), tone = r.range(-.3f, .3f) - .3f * wear * std::exp(-(a - z0) * 2);
            Vec2 s[] = {{back - e, a}, {face(a) + e, a}, {face(b) + e, b}, {back - e, b}};
            f.extrude(s, w + 2 * e, rough, {}, tone);
        }
    }

    std::vector<size_t> bays{};
    float pitch = 1.56f;
    void precastBay() {
        // The hooded fin leans out with height and shades the glass below it.
        Vec2 fin[] = {{-1.05f, 0},     {-.36f, 0},       {-.3f, .06f},           {0, 1.02f},
                      {0, storey - .5f}, {-.16f, storey - .016f}, {-1.05f, storey - .016f}};
        Vec2 head[] = {{-1.05f, 2.72f}, {-.6f, 2.72f}, {-.5f, 2.84f}, {-.5f, storey - .016f}, {-1.05f, storey - .016f}};
        for (int v = 0; v < 7; v++) {
            bool boarded = v == 6; // Storm repair
            Prototype p;
            p.name = "Precast fin and window bay";
            Frame a{p.meshes.emplace_back(), fins};
            float w = pitch;
            a.offset(-w / 2, 0, 0).extrude(fin, .19f, precast);
            a.offset(-w / 2, .003f, 0).box({0, -.004f, .5f * (1.02f + storey - .5f)}, {.13f, .022f, storey - 1.6f}, precast, .008f, -.3f);
            a.extrude(head, w - .19f, precast);
            auto s = a.as(sash).offset(0, -.93f, 1.02f);
            float h = 1.7f, l = w - .19f;
            for (float z : {.03f, h - .03f})
                s.box({0, 0, z}, {l, .11f, .06f}, bronze, .004f);
            for (float u : {-l / 2 + .025f, .12f * l, l / 2 - .025f})
                s.box({u, 0, h / 2}, {.05f, .11f, h}, bronze, .004f);
            s.box({0, .1f, .005f}, {l, .16f, .02f}, bronze, .003f);
            s.box({.31f * l, .01f, .5f}, {.38f * l, .07f, .045f}, bronze, .003f);
            if (boarded) s.box({-.19f * l, .02f, h / 2}, {.62f * l, .02f, h - .08f}, mat_id(B::WeatheredTimber), .003f);
            else s.as(panes).offset(-.19f * l, 0, .06f).pane(.62f * l - .06f, h - .12f, tinted);
            s.as(panes).offset(.31f * l, .008f, .06f).pane(.38f * l - .06f, h - .12f, tinted);
            float drops[] = {0, .3f, .55f, 1, .85f, .12f, 0};
            float d = drops[v] * (h - .1f);
            auto b = s.as(rooms).offset(0, -.14f, h - .06f);
            b.box({0, 0, -.02f}, {l, .06f, .05f}, blind);
            int slats = int(d / .045f);
            for (int i = 0; i < slats; i++)
                b.offset(0, 0, -.05f - i * .045f).local(Mat4::rotation_x(v == 3 ? -1.05f : -.6f)).box({}, {l - .03f, .046f, .002f}, blind);
            bays.push_back(repeat(std::move(p)));
        }
    }

    void elevation(int s) {
        auto f = group("Elevation", fins, side(s));
        float run = half(s) - corner;
        int n = s % 2 ? 2 * int(std::round((run - shaft) / 1.56f)) : int(std::round(2 * run / 1.56f));
        for (int j = 0; j < upper; j++) {
            float z = plinth + first + j * storey;
            for (int k = 0; k < n; k++) {
                float w = s % 2 ? 2 * (run - shaft) / n : 2 * run / n;
                float u = s % 2 ? (k < n / 2 ? -run + (k + .5f) * w : shaft + (k - n / 2 + .5f) * w)
                                : (k + .5f) * w - run;
                Rng r(seed.child("bay", s).child(j).child(k));
                float tenant = value_noise(phase + Vec3{k * .21f, j * 1.3f + 9.f * s, 2});
                int v = r.chance(.55f) ? std::min(5, int(tenant * 6)) : r.range_int(0, 5);
                float tone = r.range(.86f, 1.1f);
                if (Rng(seed.child("gust", s).child(j).child(k)).chance(.3f * env.wind_damage)) v = 6;
                place(bays[v], f.xf * at(u, 0, z) * Mat4::scale({w / pitch, 1, 1}), tone);
                // Spandrel and sloping sill are continuous castings with their own washes.
                Vec2 sec[] = {{-.95f, 1.03f}, {-.66f, .92f}, {-.5f, .7f}, {-.5f, .012f}, {-.95f, .012f}};
                for (int e = 0; e < 4; e++) {
                    bool face = e == 2;
                    auto m = grid(8, face ? 7 : 1, precast, fins, [&](float q, float t, SurfaceAttrs &a) {
                        Vec2 c = sec[e + 1] * (1 - t) + sec[e] * t;
                        Vec3 p{u + (.5f - q) * (w - .19f), c.x, z + c.y};
                        stain(a, f.xf.transform_point(p), 1.1f * (.95f - c.y));
                        float jamb = std::min(q, 1 - q);
                        a.color_jitter = clampf(a.color_jitter - .5f * wear * std::exp(-jamb * 14), -1, 1);
                        return p;
                    });
                    append_mesh(f.m, m, f.xf);
                }
            }
        }
        // Coffered cap beam ties the fins together below the parapet.
        float len = 2 * run;
        Vec2 cap[] = {{-1.05f, deck}, {-.18f, deck}, {.02f, deck + .22f}, {.02f, top - .04f}, {-.02f, top}, {-1.05f, top}};
        int parts = std::max(1, int(len / 4));
        for (int i = 0; i < parts; i++) {
            float u = ((i + .5f) / parts - .5f) * len;
            f.offset(u, -.002f, 0).extrude(cap, len / parts - .016f, precast, {}, .1f * std::sin(i * 5.f));
            auto m = grid(int(len / parts * 5), 8, precast, fins, [&](float q, float t, SurfaceAttrs &a) {
                Vec3 p{u + (.5f - q) * (len / parts - .02f), .022f, deck + .23f + t * (top - deck - .28f)};
                stain(a, f.xf.transform_point(p), top - p.z);
                return p;
            });
            append_mesh(f.m, m, f.xf);
        }
        f.box({0, -.75f, deck - .02f}, {len, .55f, .03f}, dark);
        f.box({0, -.8f, plinth + first - .16f}, {2 * run, 1.6f, .34f}, rough, .012f, -.2f);
    }

    void structure() {
        auto a = group("Concrete frame", frame);
        a.as(base).box({0, 0, (plinth - .85f) / 2}, {2 * ex - .9f, 2 * y - .9f, plinth + .85f}, concrete, .015f);
        float z0 = plinth + first - .33f;
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                auto c = a.offset(sx * (ex - corner / 2), sy * (y - corner / 2), 0);
                pier(c, seed.child("corner", int(sx * 2 + sy + 3)), corner, -corner / 2, corner / 2, corner / 2, -.8f,
                     9, top + .16f);
                c.box({0, 0, top + .18f}, {corner - .05f, corner - .05f, .05f}, zinc, .01f);
            }
        for (int s = 0; s < 4; s++) {
            auto f = a.local(side(s));
            float run = half(s) - corner;
            int n = std::max(2, int(std::round(2 * run / 4.6f)));
            for (int i = 1; i < n; i++) {
                float u = (float(i) / n - .5f) * 2 * run;
                if (s % 2 && std::abs(u) < shaft + .4f) continue;
                if (!s && std::abs(u) < 3.2f) u = std::copysign(3.2f, u); // Clear of the doors
                pier(f.offset(u, 0, 0), seed.child("pier", s).child(i), .62f, -2.5f, -1.45f, -.25f, -.5f, 2.55f, z0);
            }
        }
        a.box({0, 0, z0 + .04f}, {2 * ex - .7f, 2 * y - .7f, .12f}, rough, 0, -.15f);
        // Stair towers: blind board-marked shafts with one glazed slot.
        for (int s : {1, 3}) {
            float h = top + (s == 3 ? 2.35f : 1.55f), d = 1.05f;
            auto f = a.local(side(s));
            auto key = seed.child("shaft", s);
            for (float t : {-1.f, 1.f}) {
                float w = shaft - .3f;
                boards(f.offset(t * (.3f + w / 2), d, 0), key.child(int(t + 2)), w, -.6f, h, h);
                boards(f.offset(t * shaft, d - 1.3f, 0).local(Mat4::rotation_z(-t * kHalfPi)), key.child(int(t + 6)), 2.6f,
                       -.6f, h, h);
            }
            boards(f.offset(0, -2.2f, 0).local(Mat4::rotation_z(kPi)), key.child("back"), 2 * shaft, deck, h, h);
            f.box({0, -.62f, h - .12f}, {2 * shaft - .08f, 3.2f, .2f}, rough, .02f);
            f.box({0, -.62f, h + .02f}, {2 * shaft - .5f, 2.7f, .06f}, ply);
            for (float t : {-1.f, 1.f})
                f.box({t * (shaft - .13f), -.62f, h + .02f}, {.3f, 3.36f, .07f}, zinc, .01f);
            for (float v : {-2.15f, .92f})
                f.box({0, v, h + .02f}, {2 * shaft, .3f, .07f}, zinc, .01f);
            f.box({0, d - 1.6f, h / 2}, {.7f, .05f, h - .4f}, dark);
            for (float z = 1.f; z < h - 1.4f; z += 1.675f) {
                f.as(panes).offset(0, d - .42f, z).pane(.56f, 1.6f, tinted);
                f.as(sash).box({0, d - .4f, z - .03f}, {.6f, .12f, .06f}, bronze, .004f);
                f.as(rooms).box({0, d - 1.f, z + .3f}, {.6f, .9f, .16f}, rough);
            }
            for (float u : {-.28f, .28f})
                f.as(sash).box({u, d - .4f, h / 2 + .2f}, {.05f, .12f, h - 1.4f}, bronze, .004f);
            f.box({0, d - .28f, .45f}, {.6f, .5f, 1.1f}, rough);
            f.box({0, d - .28f, h - .55f}, {.6f, .5f, 1.f}, rough);
        }
        // Storey plates end behind the window line.
        auto r = a.as(rooms);
        for (int j = 0; j <= upper; j++) {
            float z = j ? plinth + first + (j - 1) * storey : plinth;
            float h = j ? storey : first, w = 2 * ex - 2.1f, d = 2 * y - 2.1f;
            if (j) r.box({0, 0, z + .3f}, {w, d, .56f}, concrete);
            r.box({0, 0, z + (j ? .6f : .01f)}, {w, d, .02f}, carpet);
            r.box({0, 0, z + h - .63f}, {w, d, .03f}, white);
            r.box({0, 0, z + h / 2}, {.9f * ex, .5f * y, h - .3f}, j % 2 ? white : rough);
            for (int k = -5; k <= 5; k++)
                for (float t : {-1.f, 1.f})
                    r.box({k * ex / 6, t * (y - 2.7f), z + h - .65f}, {1.2f, .3f, .03f}, blind);
            Rng q(seed.child("rooms", j));
            for (int k = 0; k < 6 && j; k++) {
                float u = q.range(-.8f, .8f) * ex, t = q.chance(.5f) ? 1.f : -1.f;
                r.box({u, t * .62f * y, z + 1.8f}, {.12f, .4f * y, 2.4f}, k % 2 ? white : carpet);
            }
            for (int k = 0; k < 26 && j; k++) {
                float u = q.range(-.86f, .86f) * ex, t = q.chance(.5f) ? 1.f : -1.f, v = q.range(1.9f, 3.f);
                r.box({u, t * (y - v), z + 1.32f}, {1.5f, .75f, .05f}, blind);
                r.box({u + .2f, t * (y - v), z + 1.6f}, {.5f, .05f, .38f}, dark);
                r.box({u - .5f, t * (y - v), z + .95f}, {.45f, .6f, .7f}, bronze);
            }
        }
    }

    // Glazed ground floor withdrawn behind the pier line.
    void lobby() {
        auto a = group("Ground floor", sash);
        for (int s = 0; s < 4; s++) {
            auto f = a.local(side(s) * at(0, -2.55f, plinth));
            float w = half(s) - 2.55f, h = first - .36f;
            if (s == 2) {
                boards(f.as(frame), seed.child("rear wall"), 2 * w, 0, h, h);
                f.as(entry).box({3.2f, .03f, 1.1f}, {1.05f, .08f, 2.2f}, bronze, .01f);
                f.as(entry).box({-3.8f, .03f, 1.45f}, {3.2f, .08f, 2.9f}, enamel, .01f);
                for (int i = 1; i < 9; i++)
                    f.as(entry).box({-3.8f, .08f, i * .32f}, {3.1f, .014f, .03f}, bronze);
                continue;
            }
            int n = 2 * int(w / 1.5f) + 1;
            float p = 2 * w / n;
            for (int i = 0; i <= n; i++) {
                float u = i * p - w;
                f.box({u, 0, h / 2}, {.065f, .16f, h}, bronze, .004f);
                if (i == n) break;
                bool door = s == 0 && std::abs(2 * i + 1 - n) <= 2;
                auto b = f.offset(u + p / 2, 0, 0);
                b.box({0, 0, 2.45f}, {p, .14f, .07f}, bronze, .004f);
                b.as(panes).offset(0, 0, 2.5f).pane(p - .07f, h - 2.55f, tinted);
                b.as(panes).offset(0, 0, door ? .18f : .1f).pane(p - .07f, 2.24f, door ? clear : tinted);
                b.box({0, 0, .05f}, {p, .14f, door ? .16f : .1f}, bronze, .004f);
                if (!door) continue;
                auto d = b.as(entry);
                d.box({0, 0, 1.2f}, {.09f, .07f, 2.4f}, bronze, .004f);
                for (float t : {-.13f, .13f})
                    d.pipe({{t, .03f, .85f}, {t, .1f, .85f}, {t, .1f, 1.5f}, {t, .03f, 1.5f}}, .015f, zinc, .03f);
            }
            f.box({0, 0, h - .04f}, {2 * w, .16f, .08f}, bronze, .004f);
        }
        // Thin cast canopy with a deep upstand over the doors.
        auto c = a.as(entry).offset(0, y - 2.6f, plinth);
        Vec2 slab[] = {{0, 2.62f}, {4.35f, 2.72f}, {4.45f, 2.8f}, {4.45f, 3.32f}, {4.3f, 3.32f}, {4.3f, 2.98f}, {0, 2.98f}};
        c.extrude(std::span(slab), 5.2f, precast);
        for (float t : {-1.f, 1.f})
            c.box({t * 2.52f, 2.2f, 3.05f}, {.16f, 4.4f, .54f}, precast, .015f, -.08f);
        for (float u : {-1.5f, 0.f, 1.5f})
            for (float v : {1.1f, 3.1f})
                c.offset(u, v, 2.6f).cone(0, .1f, .1f, .08f, blind, 20);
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

    void roof() {
        auto a = group("Roof", cover, at(0, 0, deck));
        a.box({0, 0, -.05f}, {2 * ex - 1.f, 2 * y - 1.f, .24f}, concrete);
        membrane(a.offset(0, 0, .075f), {-ex + .95f, -y + .95f}, {ex - .95f, y - .95f}, ply, 7, 1.02f);
        for (int s = 0; s < 4; s++) {
            auto f = a.local(side(s));
            float run = half(s) - 1;
            f.offset(0, -1.1f, .17f).local(Mat4::rotation_x(.785f)).box({}, {2 * run, .2f, .02f}, ply, 0, -.4f);
            f.box({0, -1.06f, .5f}, {2 * run, .02f, .7f}, ply, 0, -.25f);
            f.box({0, -1.075f, .86f}, {2 * run, .02f, .06f}, zinc);
            int n = int(run / 1.5f);
            for (int i = 0; i < n; i++) {
                float u = ((i + .5f) / n - .5f) * 2 * (half(s) - corner);
                f.box({u, -.51f, top - deck + .02f}, {2 * (half(s) - corner) / n - .008f, 1.16f, .04f}, zinc, .005f,
                      .12f * std::sin(i * 8.f + s));
            }
        }
        // Mechanical penthouse, with acoustic louvres in two cast walls.
        auto p = a.offset(-1.4f, -1.9f, 0);
        float w = 9.2f, d = 5.6f, h = 3.1f;
        for (int s = 0; s < 4; s++) {
            bool e = s % 2;
            auto f = p.as(frame).local(Mat4::rotation_z(-s * kHalfPi) * at(0, (e ? w : d) / 2, 0));
            boards(f, seed.child("penthouse", s), e ? d : w, 0, h, h);
            float l = e ? 3.2f : 4.4f, o = s == 0 ? -1.6f : 0;
            auto g = f.as(plant).offset(o, .02f, 1.62f);
            g.box({0, 0, 0}, {l, .05f, 1.7f}, dark);
            for (int i = 0; i < 12; i++)
                g.local(at(0, .06f, -.78f + i * .142f) * Mat4::rotation_x(-.65f)).box({}, {l, .17f, .014f}, bronze);
            for (float t : {-1.f, 0.f, 1.f})
                g.box({t * l / 2, .07f, 0}, {.06f, .16f, 1.78f}, bronze, .005f);
            for (float t : {-1.f, 1.f})
                g.box({0, .07f, t * .87f}, {l + .06f, .16f, .06f}, bronze, .005f);
            if (!s) f.as(entry).box({2.5f, .03f, 1.08f}, {.98f, .07f, 2.1f}, enamel, .01f);
        }
        p.box({0, 0, h - .1f}, {w - .1f, d - .1f, .2f}, rough);
        membrane(p.offset(0, 0, h + .012f), {-w / 2 + .3f, -d / 2 + .3f}, {w / 2 - .3f, d / 2 - .3f}, ply, 6, 1.02f);
        for (float t : {-1.f, 1.f}) {
            p.box({0, t * (d / 2 - .13f), h + .06f}, {w + .1f, .36f, .14f}, zinc, .01f);
            p.box({t * (w / 2 - .13f), 0, h + .06f}, {.36f, d + .1f, .14f}, zinc, .01f);
        }
        auto u = p.as(plant).offset(0, 0, h);
        u.offset(-2.4f, .3f, 0).box({0, 0, .16f}, {2.f, 2.f, .3f}, zinc, .01f);
        u.offset(-2.4f, .3f, .3f).cone(0, .92f, .84f, .5f, enamel, 36);
        fan(u.offset(-2.4f, .3f, .62f), .8f, zinc, bronze);
        for (float v : {-1.2f, 1.2f}) {
            u.offset(1.2f, v, 0).cone(0, .3f, .3f, .9f, zinc, 20);
            u.offset(1.2f, v, .85f).cone(0, .46f, .24f, .26f, zinc, 20);
        }
        u.rod({3.6f, -1.8f, 0}, {3.6f, -1.8f, 3.1f}, .03f, zinc, 8);
        for (float z : {1.9f, 2.4f, 2.9f})
            u.rod({3.2f, -1.8f, z}, {4.f, -1.8f, z}, .012f, zinc, 6);

        // Condensing units and duct on sleepers.
        auto q = a.as(plant).offset(0, 0, .09f);
        for (int i = 0; i < 3; i++) {
            auto c = q.offset(6.2f + (i % 2) * .1f, -4.4f + i * 2.25f, 0);
            for (float v : {-.55f, .55f})
                c.box({0, v, .08f}, {2.3f, .14f, .16f}, mat_id(B::WeatheredTimber), .008f);
            c.box({0, 0, .74f}, {2.1f, 1.5f, 1.12f}, enamel, .02f, i * .1f);
            for (float t : {-1.f, 1.f}) {
                c.box({0, t * .755f, .72f}, {1.86f, .02f, .84f}, dark);
                for (int k = -8; k <= 8; k++)
                    c.box({k * .11f, t * .77f, .72f}, {.014f, .02f, .84f}, enamel);
                fan(c.offset(t * .5f, 0, 1.3f), .43f, enamel, zinc);
            }
            c.pipe({{-1.05f, .3f, .3f}, {-1.6f, .3f, .3f}, {-1.6f, .3f, .12f}, {-3.1f, .3f, .12f}}, .035f, rubber, .1f);
        }
        q.box({-8.1f, .3f, .72f}, {1.1f, 7.6f, .74f}, zinc, .012f);
        for (int i = 0; i <= 6; i++)
            q.box({-8.1f, .3f + (i / 3.f - 1) * 3.8f, .72f}, {1.18f, .05f, .82f}, zinc, .006f, .3f);
        q.box({-6.9f, -2.2f, .72f}, {1.6f, .9f, .7f}, zinc, .012f);
        for (int i = -1; i <= 1; i++) {
            q.box({-8.1f, .3f + i * 2.8f, .19f}, {1.5f, .12f, .28f}, bronze);
            for (float t : {-1.f, 1.f})
                q.box({-8.1f + t * .66f, .3f + i * 2.8f, .03f}, {.3f, .3f, .08f}, rubber);
        }
        q.box({-8.1f, 4.15f, .52f}, {1.3f, 1.f, 1.02f}, zinc, .012f);

        for (int i = 0; i < 4; i++) {
            auto s = a.as(lights).offset(-4.6f + i * 2.7f, 5.1f, .08f);
            s.box({0, 0, .16f}, {1.7f, 1.7f, .34f}, zinc, .012f);
            s.box({0, 0, .345f}, {1.62f, 1.62f, .04f}, white);
            auto dome = grid(14, 14, acrylic, lights, [](float u, float v, SurfaceAttrs &) {
                float p = 2 * u - 1, q = 2 * v - 1;
                return Vec3{.8f * p, .8f * q, .37f + .3f * std::sqrt((1 - p * p) * (1 - q * q))};
            });
            append_mesh(s.m, dome, s.xf);
            s.box({0, .82f, .36f}, {1.74f, .08f, .06f}, bronze);
            s.box({0, -.82f, .36f}, {1.74f, .08f, .06f}, bronze);
            s.box({.82f, 0, .36f}, {.08f, 1.74f, .06f}, bronze);
            s.box({-.82f, 0, .36f}, {.08f, 1.74f, .06f}, bronze);
        }
        for (float v = -4.5f; v < 6; v += .78f)
            a.box({4.15f, v, .1f}, {.76f, .74f, .02f}, pad, .004f, .2f * std::sin(v * 9));
        for (float t = -5.4f; t < 4; t += .78f)
            a.box({t, 2.6f, .1f}, {.74f, .76f, .02f}, pad, .004f, .2f * std::sin(t * 9));
        for (int i = 0; i < 7; i++) {
            Rng r(seed.child("vent", i));
            float px = r.range(-ex + 2.4f, ex - 2), py = r.chance(.5f) ? r.range(6.3f, 7.2f) : r.range(-7.2f, -6.2f);
            auto v = q.offset(px, py, 0);
            v.cone(0, .19f, .08f, .16f, rubber, 16);
            v.cone(.1f, .055f, .055f, .5f, i % 2 ? zinc : rust, 12);
        }
        for (float t : {-1.f, 1.f}) {
            auto r = a.offset(t * (ex - 2.3f), y - 1.9f, .09f);
            r.cone(0, .2f, .2f, .03f, zinc, 20);
            r.cone(.03f, .15f, .1f, .12f, bronze, 12);
        }
        auto l = p.as(access).offset(w / 2 + .3f, -1.9f, 0);
        for (float v : {-.22f, .22f})
            l.rod({0, v, 0}, {0, v, h + 1}, .022f, yellow, 8);
        for (float z = .3f; z < h + .2f; z += .3f)
            l.rod({0, -.22f, z}, {0, .22f, z}, .013f, yellow, 8);
    }

    void site() {
        CutoutVolume pads;
        pads.center = {0, 1.6f, 0};
        pads.half_extents = {x + 2.2f, y + 3.9f, 1};
        pads.blend_width = 3;
        asset.cutouts.push_back(pads);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 60;
        hint.slope_deg = .5f;
        hint.relief_amplitude = .15f;
        hint.ground_material = mat_id(B::AsphaltWeathered);
        hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.preferred_target_z = .5f * deck;
        hint.preferred_camera_dist = 38;

        float x0 = -x - 2.2f, x1 = x + 2.2f, y0 = -y - 2.2f, y1 = y + 5.4f;
        auto a = group("Terrace and lawn", plaza);
        a.box({0, (y0 + y1) / 2, -.21f}, {x1 - x0, y1 - y0, .5f}, concrete, .02f);
        // Scored slabs across the front; lawn wraps the other three sides.
        float s = 1.9f;
        int n = int((x1 - x0) / s);
        for (int j = 0; j < 3; j++)
            for (int i = 0; i < n; i++) {
                float u = x0 + (i + .5f) * (x1 - x0) / n, v = y + .55f + (j + .5f) * 1.6f;
                float tone = Rng(seed.child("slab", j).child(i)).range(-.35f, .3f);
                a.box({u, v, .04f}, {(x1 - x0) / n - .014f, 1.586f, .08f}, cast, .008f, tone);
            }
        for (int i = 0; i < 3; i++)
            a.box({0, y - .2f - i * .34f, .075f + i * .125f}, {9.4f, .9f + i * .01f, .13f}, cast, .012f, .1f * i);
        a.box({0, y - 1.7f, plinth - .06f}, {2 * ex - 1.8f, 2.2f, .1f}, cast, .01f);
        for (float t : {-1.f, 1.f}) {
            a.pipe({{t * 4.4f, y - 1.f, plinth}, {t * 4.4f, y - 1.f, plinth + .92f}, {t * 4.4f, y + .3f, .98f}, {t * 4.4f, y + .3f, .08f}},
                   .024f, bronze, .06f);
            // Cast planters frame the steps.
            auto b = a.offset(t * 8.f, y + 1.5f, .08f);
            b.box({0, 0, .32f}, {5.4f, 1.7f, .64f}, precast, .03f);
            b.box({0, 0, .62f}, {5.f, 1.3f, .06f}, mat_id(B::DampSoil));
            for (int i = 0; i < 80; i++) {
                Rng r(seed.child("planter", t > 0).child(i));
                float u = r.range(-2.4f, 2.4f), v = r.range(-.55f, .55f), k = r.range(.7f, 1.4f);
                sow(r, b.xf.transform_point({u, v, .65f}), k);
            }
        }
        auto field = [&](float ax, float ay, float bx, float by) {
            auto m = grid(int((bx - ax) * 3), int((by - ay) * 3), turf, verge, [&](float u, float v, SurfaceAttrs &t) {
                Vec3 p{lerpf(ax, bx, u), lerpf(ay, by, v), 0};
                float q = fbm(phase + p * .9f, 4);
                float edge = std::min({p.x - ax, bx - p.x, p.y - ay, by - p.y});
                p.z = .045f + .05f * smoothstep(0, .4f, edge) + .02f * q;
                t.color_jitter = clampf(1.3f * q, -1, 1);
                return p;
            });
            append_mesh(a.m, m);
            for (int i = 0; i < int((bx - ax) * (by - ay) * 5); i++) {
                Rng r(seed.child("lawn", int(ax * 7 + ay * 13 + 900)).child(i));
                float u = r.range(ax + .1f, bx - .1f), v = r.range(ay + .1f, by - .1f), k = r.range(.12f, .3f);
                if (std::abs(u) < ex - .3f && std::abs(v) < y - .3f) continue;
                sow(r, {u, v, .06f}, k);
            }
        };
        field(x0 + .15f, y0 + .15f, x1 - .15f, -y + .4f);
        field(x0 + .15f, -y + .4f, -ex + .4f, y + .4f);
        field(ex - .4f, -y + .4f, x1 - .15f, y + .4f);
        // Name stone at the approach.
        auto m = a.offset(-x + .6f, y + 3.9f, .08f);
        m.box({0, 0, .55f}, {3.f, .42f, 1.1f}, precast, .02f);
        m.box({0, .215f, .62f}, {2.3f, .015f, .4f}, bronze, .004f);
        for (int i = 0; i < 5; i++)
            a.pipe({{6.4f + i * .8f, y + 4.5f, .05f}, {6.4f + i * .8f, y + 4.5f, .9f}, {6.4f + i * .8f, y + 3.9f, .9f},
                    {6.4f + i * .8f, y + 3.9f, .05f}}, .024f, zinc, .16f);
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
        asset.meshes.reserve(32);
        grasses(verge, .3f, .75f);
        precastBay();
        structure();
        for (int s = 0; s < 4; s++)
            elevation(s);
        lobby();
        roof();
        site();
        seal([&](Vec3 p) {
            return p.z > plinth && p.z < deck - .1f && std::abs(p.x) < ex - 1.1f && std::abs(p.y) < y - 1.1f;
        });
        asset.estimated_mass_kg = 4. * ex * y * (upper + 1) * 1150;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "concrete_brutalist_office";
    asset.category = "building.commercial";
    Brutalist{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_brutalist_office", "building.commercial",
                    "Five-storey board-formed concrete office with precast sun-shading fins and ribbon windows",
                    generate)
