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

constexpr float walk = .16f, ground = 4.75f, storey = 3.6f;

struct Midrise {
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

    float x = .5f * clampf(params.get_float("width", 22), 14, 40);
    float y = .5f * clampf(params.get_float("depth", 16), 12, 32);
    int upper = int(clampf(params.get_float("stories", 5), 3, 9)) - 1;
    float deck = walk + ground + upper * storey;

    PartId base = asset.register_part("Rubble footing and floors", "building.foundation");
    PartId stonework = asset.register_part("Rusticated limestone arcade", "building.facade");
    PartId walls = asset.register_part("Face and common brick", "building.wall");
    PartId joints = asset.register_part("Lime mortar", "building.mortar");
    PartId trim = asset.register_part("Terracotta sills, lintels and spandrels", "building.trim");
    PartId crown = asset.register_part("Bracketed cornice", "building.cornice");
    PartId sash = asset.register_part("Painted sash", "building.window_frame");
    PartId panes = asset.register_part("Window glass", "building.glass");
    PartId rooms = asset.register_part("Interior", "building.interior");
    PartId entry = asset.register_part("Shopfronts and doors", "building.door");
    PartId canvas = asset.register_part("Canvas awnings", "building.awning");
    PartId cover = asset.register_part("Built-up roof", "building.roof");
    PartId lights = asset.register_part("Ridge skylights", "building.skylight");
    PartId tank = asset.register_part("Wood stave water tank", "building.water_tank");
    PartId plant = asset.register_part("Roof equipment", "building.hvac");
    PartId escape = asset.register_part("Iron fire escape", "building.fire_escape");
    PartId street = asset.register_part("Sidewalk and curb", "ground.sidewalk");

    MaterialId clay(const char *name, Vec3 rgb, float nir) {
        auto m = asset.custom_materials.get(finish(mat_id(B::WeatheredRedBrick), name, rgb, nir, .83f));
        m.weathering_tint = {.058f, .042f, .034f}; // Coal soot
        return asset.custom_materials.set_material(m);
    }
    MaterialId face = clay("pressed_brick", {.188f, .069f, .041f}, .235f);
    MaterialId lime = finish(mat_id(B::LimeMortar), "sooted_mortar", {.215f, .182f, .142f}, .25f, .92f);
    MaterialId ashlar = finish(mat_id(B::SierraGranite), "bedford_limestone", {.375f, .327f, .25f}, .41f, .8f);
    MaterialId terra = finish(cast, "cream_terracotta", {.42f, .365f, .262f}, .47f, .52f);
    MaterialId green = finish(mat_id(B::DarkPaintedWood), "bottle_green_paint", {.024f, .046f, .034f}, .07f, .46f);
    MaterialId iron = finish(mat_id(B::RustedSteel), "painted_iron", {.034f, .031f, .029f}, .05f, .62f);
    MaterialId cedar = finish(mat_id(B::WeatheredTimber), "tank_cedar", {.17f, .122f, .078f}, .3f, .84f);
    MaterialId tile = finish(mat_id(B::WeatheredRedBrick), "clay_coping", {.215f, .105f, .062f}, .27f, .55f);
    MaterialId tar = finish(dark, "roof_tar", {.034f, .032f, .029f}, .045f, .7f);
    MaterialId silver = sheet("aluminized_roof_coat", {.33f, .325f, .305f}, .37f, .66f);
    MaterialId plaster = finish(dark, "interior_plaster", {.5f, .46f, .37f}, .56f, .86f);
    MaterialId shade = finish(dark, "linen_shade", {.45f, .4f, .29f}, .52f, .9f);
    MaterialId oak = finish(mat_id(B::WeatheredTimber), "oak_floor", {.2f, .118f, .057f}, .34f, .5f);
    MaterialId duck = finish(dark, "awning_duck", {.019f, .047f, .033f}, .24f, .93f);
    MaterialId enamel = finish(mat_id(B::StandingSeamSteel), "condenser_enamel", {.42f, .41f, .37f}, .46f, .5f);
    MaterialId sheetGlass = glazing("drawn_glass", {.8f, .86f, .83f}, .74f, 1.62f);
    MaterialId wired = glazing("wired_skylight", {.52f, .58f, .53f}, .5f, 1.6f);

    Mat4 side(int i) const { return Mat4::rotation_z(-i * kHalfPi) * at(0, i % 2 ? x : y, 0); }
    float half(int i) const { return i % 2 ? y : x; }
    bool formal(int i) const { return i < 2; } // Street elevations

    // Extrude an elevation outline (across, up) between two depths.
    void prism(Frame f, std::vector<Vec2> p, float y0, float y1, MaterialId id, float tint = 0) const {
        float area = 0;
        for (size_t i = 0; i < p.size(); i++) {
            Vec2 a = p[i], b = p[(i + 1) % p.size()];
            area += a.x * b.y - b.x * a.y;
        }
        if (area > 0) std::reverse(p.begin(), p.end());
        for (auto &q : p)
            q.x = -q.x;
        f.local(at(0, (y0 + y1) / 2, 0) * Mat4::rotation_z(kHalfPi)).extrude(p, y1 - y0, id, {}, tint);
    }

    size_t bricks = 0;
    void kiln() {
        bricks = asset.instances.size();
        for (int i = 0; i < 7; i++) {
            Prototype p;
            p.name = "Brick";
            auto m = geom_ops::make_beveled_box({.105f, .04f, .033f}, .0035f, face, walls);
            Vec3 q = Rng(seed.child("kiln", i)).unit_sphere() * 13;
            for (size_t k = 0; k < m.positions.size(); k++) {
                auto &v = m.positions[k];
                Vec3 s = v * 31 + q;
                v += Vec3{gradient_noise(s), gradient_noise(s + Y), gradient_noise(s + Z)} * (.001f + .0025f * wear);
                m.attrs[k].color_jitter = .3f * gradient_noise(s);
                m.attrs[k].drip_factor = .5f * wear;
            }
            p.meshes.push_back(std::move(m));
            repeat(std::move(p));
        }
    }

    // Faded sign bands painted straight onto the party wall.
    float paint(int s, Vec3 p) const {
        if (s != 3) return 0;
        float u = p.y, v = p.z - deck + 5.2f;
        bool field = std::abs(u) < 5 && std::abs(v) < 2.1f;
        if (!field) return 0;
        bool rule = std::abs(std::abs(v) - 1.75f) < .09f || std::abs(std::abs(u) - 4.65f) < .09f;
        bool band = std::abs(v - .62f) < .42f && std::abs(u) < 3.7f;
        float flake = smoothstep(-.32f, .3f, fbm(phase + p * 1.9f, 4) + .3f * (1 - wear));
        return flake * (rule || band ? .1f : .62f);
    }
    // Common bond in building coordinates; every sixth course is headers.
    void bond(Frame f, Seed key, float w, float h, int s, bool lintel = false) {
        if (w < .05f || h < .05f) return;
        f.as(joints).box({0, -.15f, h / 2}, {w, .26f, h}, lime, 0, -.25f);
        int rows = std::max(1, int(std::round(h / .0762f)));
        float rise = h / rows;
        int soldier = lintel && rows > 3 ? 3 : 0;
        bool street = formal(s);
        for (int j = 0; j < rows - (soldier ? 2 : 0); j++) {
            bool up = soldier && !j;
            float high = up ? soldier * rise : rise;
            float z = up ? high / 2 : (j + (soldier ? 2 : 0) + .5f) * rise;
            bool header = !up && !street && j % 6 == 5;
            float want = up ? .0762f : header ? .112f : .222f;
            int n = std::max(1, int(std::round(w / want)));
            float step = w / n;
            bool odd = !up && j % 2;
            for (int i = 0; i < n + odd; i++) {
                Rng r(key.child("course", j).child(i));
                float a = std::max(0.f, (i - .5f * odd) * step), b = std::min(w, (i + 1 - .5f * odd) * step);
                if (b - a < .03f) continue;
                float u = (a + b - w) / 2;
                Vec3 p = f.xf.transform_point({u, 0, z});
                float soot = wear * saturate(.35f + fbm(phase + p * Vec3{2.2f, 2.2f, .4f}, 3));
                float tone = r.range(.72f, 1.22f) * (1 + .22f * gradient_noise(phase + p * .8f)) * (1 - .38f * soot);
                if (r.chance(.05f)) tone *= .55f; // Overburnt headers
                float warm = r.range(.88f, 1.14f), cool = r.range(.8f, 1.2f);
                InstanceState st;
                st.tint_scale = {tone, tone * warm, tone * cool};
                if (!street) st.tint_scale = st.tint_scale * Vec3{1.22f, 1.72f, 1.75f};
                float white = paint(s, p);
                st.tint_scale = lerp(st.tint_scale, {2.1f, 4.9f, 6.8f}, white);
                st.nir_scale = lerpf(tone, 1.7f, white);
                st.weathering = .5f * soot;
                float tilt = r.range(-.01f, .01f), out = r.range(-.0415f, -.0375f), dz = r.range(-.001f, .001f);
                Mat4 xf = f.xf * at(u, out, z + dz) * Mat4::rotation_y(tilt + (up ? kHalfPi : 0));
                float lw = b - a - .01f, lh = high - .0095f;
                Vec3 size = up ? Vec3{lh / .21f, 1, lw / .066f} : Vec3{lw / .21f, 1, lh / .066f};
                asset.instances[bricks + r.range_int(0, 6)].add(xf * Mat4::scale(size), st);
            }
        }
    }

    std::vector<size_t> wide{}, narrow{};
    // Counterweighted double-hung sash with a stagger at the meeting rail.
    void hung(Frame a, float w, float h, float open, float pull) {
        auto f = a.as(sash);
        for (float s : {-1.f, 1.f})
            f.box({s * (w / 2 - .025f), -.05f, h / 2}, {.05f, .17f, h}, green, .004f);
        f.box({0, -.05f, h - .025f}, {w, .17f, .05f}, green, .004f);
        f.box({0, -.03f, .02f}, {w, .2f, .04f}, green, .004f);
        float l = w - .1f, half = h / 2;
        auto leaf = [&](float z, float d) {
            for (float s : {-1.f, 1.f})
                f.box({s * (l / 2 - .025f), d, z + half / 2}, {.05f, .04f, half}, green, .003f);
            f.box({0, d, z + .03f}, {l, .04f, .06f}, green, .003f);
            f.box({0, d, z + half - .02f}, {l, .04f, .045f}, green, .003f);
            f.as(panes).offset(0, d, z + .05f).pane(l - .08f, half - .09f, sheetGlass);
        };
        leaf(.03f + open, -.08f);
        leaf(half - .02f, -.035f);
        if (pull > 0) {
            f.as(rooms).box({0, -.15f, h - .05f - pull * h / 2}, {l - .02f, .008f, pull * h}, shade);
            f.as(rooms).box({0, -.15f, h - .05f - pull * h}, {l - .02f, .02f, .025f}, oak);
        }
    }
    void windows() {
        float pulls[] = {.08f, .45f, .3f, .66f, 0, .9f, 0};
        for (int i = 0; i < 7; i++) {
            bool boarded = i == 6; // Storm repair
            Prototype p;
            p.name = "Chicago triple window";
            p.meshes.reserve(1);
            Frame a{p.meshes.emplace_back(), sash};
            float h = 2.2f;
            hung(a.offset(-1.19f, 0, 0), .72f, h, i == 2 ? .34f : 0, pulls[(i * 5 + 1) % 6]);
            hung(a.offset(1.19f, 0, 0), .72f, h, i == 4 ? .5f : 0, pulls[(i * 5 + 2) % 6]);
            for (float s : {-1.f, 1.f}) {
                a.as(trim).box({s * .79f, .01f, h / 2}, {.1f, .22f, h}, terra, .014f);
                a.as(trim).rod({s * .79f, .12f, .06f}, {s * .79f, .12f, h - .06f}, .032f, terra, 10);
                a.box({s * .71f, -.04f, h / 2}, {.06f, .12f, h}, green, .004f);
            }
            for (float z : {.035f, 1.62f, h - .03f})
                a.box({0, -.04f, z}, {1.42f, .12f, .065f}, green, .004f);
            a.as(panes).offset(0, -.04f, .06f).pane(1.36f, 1.53f, sheetGlass);
            a.as(panes).offset(0, -.04f, 1.65f).pane(1.36f, .5f, sheetGlass);
            for (int k = -1; k <= 1; k++)
                a.box({k * .34f, -.035f, 1.9f}, {.02f, .035f, .5f}, green);
            float drop = pulls[i];
            if (drop > 0) a.as(rooms).box({0, -.13f, h - .04f - drop * 1.05f}, {1.38f, .008f, 2.1f * drop}, shade);
            if (boarded) a.box({0, .05f, h / 2}, {1.5f, .02f, h - .04f}, cedar, .003f);
            wide.push_back(repeat(std::move(p)));

            Prototype q;
            q.name = "Double-hung window";
            Frame b{q.meshes.emplace_back(), sash};
            hung(b, 1.05f, 1.95f, i == 3 ? .42f : 0, pulls[i]);
            if (boarded) b.box({0, .05f, .98f}, {1.03f, .02f, 1.9f}, cedar, .003f);
            narrow.push_back(repeat(std::move(q)));
        }
    }

    // Moulded terracotta: a framed field with a raised boss and leaves.
    size_t panelId = 0, bracketId = 0, dentilId = 0, rosetteId = 0;
    void ornaments() {
        {
            Prototype p;
            p.name = "Terracotta spandrel ornament";
            Frame a{p.meshes.emplace_back(), trim};
            a.box({0, 0, 0}, {2.96f, .07f, .56f}, terra, .012f);
            for (float s : {-1.f, 1.f}) {
                a.box({0, .045f, s * .245f}, {2.96f, .04f, .06f}, terra, .014f);
                a.box({s * 1.445f, .045f, 0}, {.06f, .04f, .5f}, terra, .014f);
            }
            for (int k = -4; k <= 4; k++) {
                auto c = a.offset(k * .31f, .035f, 0).local(Mat4::rotation_x(-kHalfPi));
                c.rim(0, .125f, .026f, .03f, terra, 20);
                c.cone(0, .05f, .025f, .045f, terra, 12);
                for (int i = 0; i < 4; i++)
                    c.local(Mat4::rotation_z(i * kHalfPi + .785f)).box({.155f, 0, .012f}, {.09f, .035f, .026f}, terra, .01f);
            }
            panelId = repeat(std::move(p));
        }
        {
            Prototype p;
            p.name = "Cornice modillion";
            Frame a{p.meshes.emplace_back(), crown};
            Vec2 s[] = {{0, .42f}, {0, -.3f}, {.09f, -.34f}, {.17f, -.27f}, {.2f, -.1f}, {.3f, .06f}, {.46f, .13f},
                        {.58f, .14f}, {.64f, .22f}, {.62f, .34f}, {.6f, .42f}};
            a.extrude(s, .17f, terra);
            a.box({0, .32f, .4f}, {.23f, .66f, .05f}, terra, .01f);
            a.local(at(-.1f, .1f, -.22f) * Mat4::rotation_y(kHalfPi)).cone(0, .085f, .085f, .2f, terra, 16);
            a.local(at(-.1f, .54f, .24f) * Mat4::rotation_y(kHalfPi)).cone(0, .075f, .075f, .2f, terra, 16);
            bracketId = repeat(std::move(p));
        }
        {
            Prototype p;
            p.name = "Dentil";
            Frame a{p.meshes.emplace_back(), crown};
            a.box({0, .05f, 0}, {.1f, .13f, .14f}, terra, .008f);
            dentilId = repeat(std::move(p));
        }
        {
            Prototype p;
            p.name = "Frieze rosette";
            Frame a{p.meshes.emplace_back(), crown};
            auto c = a.local(Mat4::rotation_x(-kHalfPi));
            c.rim(0, .17f, .03f, .04f, terra, 24);
            c.cone(0, .06f, .03f, .06f, terra, 12);
            for (int i = 0; i < 8; i++)
                c.local(Mat4::rotation_z(i * kTwoPi / 8)).box({.095f, 0, .02f}, {.09f, .035f, .035f}, terra, .012f);
            rosetteId = repeat(std::move(p));
        }
    }

    static constexpr float pierW = .92f, open = 3.1f;
    int bayCount(int s) const { return std::max(2, int(std::round((2 * half(s) - pierW) / (open + pierW)))); }

    size_t choose(const std::vector<size_t> &set, Seed key) const {
        if (Rng(key.child("gust")).chance(.3f * env.wind_damage)) return set.back();
        return set[Rng(key).range_int(0, 5)];
    }

    void streetFront(int s) {
        int n = bayCount(s);
        float pier = (2 * half(s) - n * open) / (n + 1), pitch = open + pier;
        auto f = group("Street elevation", trim, side(s));
        for (int j = 0; j < upper; j++) {
            float z = walk + ground + j * storey;
            for (int i = 0; i <= n; i++) {
                float u = (i - .5f * n) * pitch;
                auto key = seed.child("street", s).child(j).child(i);
                // Continuous piers stand proud of the window bays.
                bond(f.offset(u, 0, z), key.child("pier"), pier, storey, s);
                for (float t : {-1.f, 1.f})
                    f.as(joints).box({u + t * (pier / 2 - .03f), -.2f, z + storey / 2}, {.06f, .24f, storey}, face, 0, -.2f);
                if (i == n) break;
                auto b = f.offset(u + pitch / 2, -.17f, z);
                bond(b, key.child("apron"), open, .83f, s);
                b.box({0, .1f, .895f}, {open + .16f, .36f, .13f}, terra, .016f, -.15f);
                b.box({0, .2f, .815f}, {open + .1f, .14f, .05f}, terra, .01f, -.25f);
                place(panelId, b.xf * at(0, .03f, .43f), Rng(key.child("glaze")).range(.88f, 1.06f));
                place(choose(wide, key.child("window")), b.xf * at(0, -.1f, .96f));
                b.box({0, .015f, 3.3f}, {open, .17f, .28f}, terra, .014f);
                b.box({0, .1f, 3.43f}, {open, .09f, .06f}, terra, .012f);
                b.box({0, .11f, 3.29f}, {.2f, .06f, .32f}, terra, .02f);
                bond(b.offset(0, 0, 3.46f), key.child("head"), open, storey - 3.46f, s);
            }
        }
        // Pier capitals gather beneath the cornice.
        for (int i = 0; i <= n; i++) {
            float u = (i - .5f * n) * pitch;
            f.box({u, .03f, deck - .33f}, {pier + .1f, .17f, .34f}, terra, .016f);
            f.box({u, .06f, deck - .13f}, {pier + .18f, .24f, .08f}, terra, .014f);
            f.box({u, .05f, deck - .54f}, {pier + .06f, .12f, .06f}, terra, .014f);
            for (float t : {-.24f, 0.f, .24f})
                f.rod({u + t, .118f, deck - .47f}, {u + t, .118f, deck - .19f}, .042f, terra, 10);
        }
        arcade(f, s, n, pier, pitch);
        cornice(f, s);
    }

    void arcade(Frame f, int s, int n, float pier, float pitch) {
        constexpr float ro = 1.98f, ri = 1.55f, spring = 2.35f;
        auto a = f.as(stonework).offset(0, .06f, walk);
        float band = ground - .5f;
        for (int i = 0; i <= n; i++) {
            float u = (i - .5f * n) * pitch;
            float w = pier + (i == 0 || i == n ? .06f : 0);
            float shift = i == 0 ? -.03f : i == n ? .03f : 0;
            a.box({u + shift, -.34f, .05f}, {w + .1f, .9f, .9f}, ashlar, .03f, -.35f);
            a.box({u + shift, -.4f, spring / 2}, {w - .05f, .7f, spring}, ashlar, 0, -.5f);
            int rows = 4;
            float h = (spring - .5f) / rows;
            for (int j = 0; j < rows; j++) {
                float tone = Rng(seed.child("quoin", s).child(i).child(j)).range(-.28f, .25f);
                a.box({u + shift, -.33f, .5f + (j + .5f) * h}, {w, .74f, h - .022f}, ashlar, .034f, tone);
            }
            a.box({u + shift, -.32f, (spring + band) / 2}, {w + .02f, .56f, band - spring}, ashlar, 0, -.45f);
            a.box({u + shift, -.31f, spring + .02f}, {w + .09f, .82f, .13f}, ashlar, .022f);
            if (i == n) break;
            float c = u + pitch / 2;
            auto b = a.offset(c, 0, 0);
            // Flat backing with an arched cutout, then coursed blocks above it.
            constexpr int seg = 14;
            for (int k = 0; k < seg; k++) {
                float p0 = kPi * k / seg, p1 = kPi * (k + 1) / seg;
                Vec2 in0{ri * std::cos(p0), spring + ri * std::sin(p0)}, in1{ri * std::cos(p1), spring + ri * std::sin(p1)};
                prism(b, {in0, in1, {in1.x, band}, {in0.x, band}}, -.6f, -.04f, ashlar, -.45f);
            }
            for (int k = 0; k < 11; k++) {
                float e = .006f, p0 = kPi * k / 11 + e, p1 = kPi * (k + 1) / 11 - e;
                bool key = k == 5;
                float r0 = key ? ri - .07f : ri, r1 = key ? ro + .1f : ro + (k % 2 ? 0 : -.09f), m = (p0 + p1) / 2;
                float tone = Rng(seed.child("voussoir", s).child(i).child(k)).range(-.25f, .28f);
                auto at2 = [&](float r, float p) { return Vec2{r * std::cos(p), spring + r * std::sin(p)}; };
                prism(b, {at2(r0, p0), at2(r1, p0), at2(r1, m), at2(r1, p1), at2(r0, p1), at2(r0, m)}, -.5f,
                      key ? .1f : .045f, ashlar, tone);
            }
            int rows2 = 4;
            float h2 = (band - spring - .09f) / rows2;
            for (int j = 0; j < rows2; j++) {
                float z0 = spring + .09f + j * h2, lower = z0 - spring;
                float cut = lower < ro ? std::sqrt(ro * ro - lower * lower) : 0;
                float edge = pitch / 2;
                if (edge - cut < .1f) continue;
                for (float t : {-1.f, 1.f}) {
                    float tone = Rng(seed.child("spandrel", s).child(i).child(j * 2 + (t > 0))).range(-.25f, .22f);
                    float w0 = cut + .02f, w1 = edge - .008f;
                    b.box({t * (w0 + w1) / 2, -.12f, z0 + h2 / 2}, {w1 - w0, .3f, h2 - .022f}, ashlar, .028f, tone);
                }
            }
            shopfront(b.as(entry).offset(0, -.52f, 0), s == 0 && i == n / 2, ri, spring, i + 10 * s);
        }
        // Entablature between the stone base and the brick shaft.
        Vec2 belt[] = {{-.4f, band}, {.02f, band}, {.06f, band + .05f}, {.06f, band + .2f}, {.13f, band + .25f},
                       {.32f, band + .33f}, {.36f, band + .42f}, {.34f, band + .46f}, {-.1f, band + .54f}, {-.4f, band + .54f}};
        a.extrude(belt, 2 * half(s), terra, s ? Vec2{1, 0} : Vec2{0, 1});
        int teeth = int(2 * half(s) / .19f);
        for (int i = 0; i < teeth; i++)
            place(dentilId, a.xf * at(((i + .5f) / teeth - .5f) * 2 * half(s), .1f, band + .23f) * Mat4::scale({.9f, .9f, .8f}));
    }

    void shopfront(Frame f, bool main, float r, float spring, int id) {
        float w = 2 * r;
        float z0 = main ? .02f : .52f;
        if (!main) {
            f.box({0, 0, .25f}, {w, .14f, .54f}, green, .01f);
            for (int k = -1; k <= 1; k++)
                f.box({k * 1.f, .075f, .27f}, {.8f, .02f, .32f}, green, .01f, .35f);
        }
        f.box({0, .01f, spring + .02f}, {w, .16f, .12f}, green, .01f);
        for (float u : {-r + .04f, -.5f, .5f, r - .04f})
            f.box({u, 0, (z0 + spring) / 2}, {.08f, .13f, spring - z0}, green, .008f);
        for (int k = -1; k <= 1; k++)
            if (!(main && !k)) f.as(panes).offset(k * 1.f, 0, z0).pane(.93f, spring - z0 - .02f, sheetGlass);
        if (main) {
            f.box({0, -.02f, 1.08f}, {.92f, .06f, 2.14f}, oak, .01f, -.3f);
            f.as(panes).offset(0, .013f, .9f).pane(.6f, 1.05f, clear);
            f.box({0, .015f, 1.42f}, {.62f, .01f, 1.08f}, dark);
            f.pipe({{.36f, .01f, .9f}, {.36f, .09f, .9f}, {.36f, .09f, 1.25f}, {.36f, .01f, 1.25f}}, .013f, zinc, .02f);
            f.box({0, .2f, .02f}, {w, .8f, .1f}, ashlar, .02f, -.3f);
        }
        // Fanlight with radial bars.
        std::vector<Vec3> fan;
        for (int k = 0; k <= 20; k++) {
            float p = kPi * k / 20;
            fan.push_back({-(r - .05f) * std::cos(p), 0, spring + .08f + (r - .09f) * std::sin(p)});
        }
        std::reverse(fan.begin(), fan.end());
        f.as(panes).poly(fan, sheetGlass);
        for (int k = 0; k < 20; k++)
            f.rod(fan[k], fan[k + 1], .042f, green, 6);
        for (int k = 1; k < 6; k++) {
            float p = kPi * k / 6;
            f.rod({.42f * std::cos(p), 0, spring + .06f + .42f * std::sin(p)},
                  {(r - .06f) * std::cos(p), 0, spring + .06f + (r - .08f) * std::sin(p)}, .018f, green, 6);
        }
        for (int k = 0; k < 10; k++) {
            float p = kPi * k / 10, q = kPi * (k + 1) / 10;
            f.rod({.42f * std::cos(p), 0, spring + .06f + .42f * std::sin(p)},
                  {.42f * std::cos(q), 0, spring + .06f + .42f * std::sin(q)}, .018f, green, 6);
        }
        auto in = f.as(rooms);
        for (int k = 0; k < 7 && !main; k++) {
            Rng q(seed.child("display", id).child(k));
            float u = q.range(-1.3f, 1.3f), v = q.range(-.8f, -.3f), a = q.range(.15f, .45f), h = q.range(.2f, .9f);
            in.box({u, v, .5f + h / 2}, {a, a, h}, k % 3 ? (k % 2 ? oak : plaster) : tile, .02f, .4f * std::sin(k * 5.f + id));
        }
        in.box({0, -.62f, .46f}, {w, .9f, .06f}, oak);
        for (float u : {-.8f, .8f}) {
            in.rod({u, -1.2f, 2.6f}, {u, -1.2f, 4.2f}, .01f, iron, 6);
            in.offset(u, -1.2f, 2.42f).cone(0, .19f, .05f, .2f, plaster, 16);
        }
        bool torn = Rng(seed.child("awning", id)).chance(.8f * env.wind_damage);
        if (main || id % 3 == 1 || torn) return;
        // Canvas on a pipe frame sags slightly between its ribs.
        auto a = f.as(canvas).offset(0, .62f, spring + .02f);
        auto cloth = grid(24, 6, duck, canvas, [&](float u, float v, SurfaceAttrs &q) {
            q.color_jitter = std::sin(u * 12 * kPi) > 0 ? .1f : -.1f;
            q.wear = wear * v * .6f;
            float sag = .035f * std::sin(v * kPi) * (1 + .4f * std::cos(u * 8 * kPi));
            return Vec3{(.5f - u) * (w + .1f), 1.25f * (1 - v), -.02f + .92f * v - sag};
        });
        append_mesh(a.m, cloth, a.xf);
        auto under = grid(24, 1, duck, canvas, [&](float u, float v, SurfaceAttrs &) {
            return Vec3{(.5f - u) * (w + .1f), 1.255f, -.26f + .025f * std::abs(std::sin(u * 12 * kPi)) + v * .24f};
        });
        append_mesh(a.m, under, a.xf);
        a.m.double_sided = true;
        for (float t : {-1.f, 1.f}) {
            Vec3 tri[] = {{t * (w / 2 + .05f), 1.25f, -.02f}, {t * (w / 2 + .05f), 0, .9f}, {t * (w / 2 + .05f), 0, -.02f}};
            if (t < 0) std::swap(tri[0], tri[1]);
            a.poly(tri, duck);
            a.rod({t * w / 2, 0, -.04f}, {t * w / 2, 1.24f, -.04f}, .014f, iron, 6);
        }
        a.rod({-w / 2, 1.24f, -.03f}, {w / 2, 1.24f, -.03f}, .014f, iron, 6);
    }

    void cornice(Frame f, int s) {
        auto c = f.as(crown).offset(0, 0, deck - .1f);
        float w = 2 * half(s);
        Vec2 miter = s ? Vec2{1, 0} : Vec2{0, 1};
        Vec2 frieze[] = {{-.45f, 0}, {.06f, 0}, {.12f, .07f}, {.12f, .14f}, {.07f, .18f}, {.07f, .84f}, {.16f, .9f}, {.16f, 1.f}, {-.45f, 1.f}};
        Vec2 corona[] = {{-.45f, 1.f}, {.78f, 1.f}, {.8f, 1.02f}, {.8f, 1.16f}, {.86f, 1.19f}, {.91f, 1.27f},
                         {.99f, 1.34f}, {1.02f, 1.42f}, {1.02f, 1.46f}, {-.1f, 1.6f}, {-.45f, 1.6f}};
        c.extrude(frieze, w, terra, miter);
        c.extrude(corona, w, terra, miter, .1f);
        int n = int(std::round(w / .74f));
        for (int i = 0; i <= n; i++) {
            float u = (float(i) / n - .5f) * (w - .24f);
            place(bracketId, c.xf * at(u, .07f, .56f));
            if (i < n) place(rosetteId, c.xf * at(u + .5f * (w - .24f) / n, .07f, .5f));
        }
        int teeth = int(w / .17f);
        for (int i = 0; i < teeth; i++)
            place(dentilId, c.xf * at(((i + .5f) / teeth - .5f) * w, .1f, .93f) * Mat4::scale({.95f, 1, .9f}));
        // Lead flashing laps the top bed in short lengths.
        int k = int(w / 1.9f);
        for (int i = 0; i < k; i++)
            c.offset(((i + .5f) / k - .5f) * w, .42f, 1.542f)
                .local(Mat4::rotation_x(-.125f))
                .box({}, {w / k - .008f, 1.15f, .012f}, zinc, 0, -.5f);
    }

    void plainWall(int s) {
        auto f = group("Rear and party elevations", trim, side(s));
        float w = 2 * half(s), top = deck + .95f;
        int n = s == 2 ? 5 : 3;
        float pitch = w / n;
        constexpr float ow = 1.05f, sill = .85f, oh = 1.95f;
        for (int j = -1; j < upper; j++) {
            float z = j < 0 ? -.3f : walk + ground + j * storey;
            float h = j < 0 ? walk + ground + .3f : storey;
            auto key = seed.child("common", s).child(j + 1);
            if (s == 3 && (j < 1 || j == upper - 1 || j == upper - 2)) {
                bond(f.offset(0, 0, z), key, w, h, s);
                continue;
            }
            float lo = j < 0 ? 1.65f : sill;
            for (int i = 0; i <= n; i++) {
                float a = i ? (i - .5f) * pitch + ow / 2 : 0, b = i < n ? (i + .5f) * pitch - ow / 2 : w;
                bond(f.offset((a + b - w) / 2, 0, z), key.child("pier", i), b - a, h, s);
                if (i == n) break;
                auto o = f.offset((i + .5f) * pitch - w / 2, 0, z);
                bool door = s == 2 && j < 0 && i == 1;
                if (door) {
                    float d = 2.45f;
                    o.as(entry).box({0, -.16f, d / 2 + .1f}, {ow, .08f, d}, iron, .01f, .5f);
                    o.as(entry).box({.38f, -.1f, 1.35f}, {.05f, .05f, .2f}, zinc, .01f);
                    bond(o.offset(0, 0, d), key.child("over", i), ow, h - d, s, true);
                    continue;
                }
                bond(o, key.child("apron", i), ow, lo, s);
                bond(o.offset(0, 0, lo + oh), key.child("head", i), ow, h - lo - oh, s, true);
                o.box({0, .02f, lo - .02f}, {ow + .2f, .32f, .12f}, ashlar, .014f, -.3f);
                place(choose(narrow, key.child("sash", i)), o.xf * at(0, -.08f, lo + .03f) * Mat4::scale({1, 1, (oh - .03f) / 1.95f}));
            }
        }
        bond(f.offset(0, 0, deck), seed.child("rear parapet", s), w, top - deck, s);
        parapet(f, w, top, s);
        // Star anchor plates tie the joists into the masonry.
        for (int j = 0; j < upper; j++)
            for (int i = 0; i < n * 2; i++) {
                auto q = f.offset((i + .5f) * w / (2 * n) - w / 2 + .3f, .001f, walk + ground + j * storey + .2f);
                for (int k = 0; k < 4; k++)
                    q.local(Mat4::rotation_y(k * kPi / 4)).box({0, .008f, 0}, {.27f, .018f, .035f}, k % 2 ? iron : rust);
            }
        if (s == 2)
            for (float t : {-1.f, 1.f}) {
                float u = t * (w / 2 - .35f);
                f.rod({u, .11f, .2f}, {u, .11f, deck - .2f}, .055f, rust, 12);
                f.box({u, .14f, deck - .05f}, {.32f, .26f, .3f}, zinc, .02f, -.4f);
                for (float z = 1; z < deck - 1; z += 2.1f)
                    f.box({u, .07f, z}, {.17f, .14f, .04f}, iron);
            }
    }
    // Bedded clay tile coping, one length lapped over the next.
    void parapet(Frame f, float w, float top, int s) {
        Vec2 roof[] = {{-.4f, 0}, {.07f, 0}, {.07f, .05f}, {-.1f, .13f}, {-.23f, .13f}, {-.4f, .05f}};
        int n = int(w / .62f);
        for (int i = 0; i < n; i++) {
            Rng r(seed.child("coping", s).child(i));
            float tone = r.range(-.4f, .3f), lift = r.range(0, .008f);
            auto c = f.as(cover).offset(((i + .5f) / n - .5f) * w, 0, top + lift);
            c.extrude(roof, w / n - .01f, tile, {}, tone);
            c.box({-w / n / 2 + .04f, -.165f, .078f}, {.06f, .46f, .13f}, tile, .02f, tone - .2f);
        }
        f.as(cover).box({0, -.3f, (deck + top) / 2}, {w - .5f, .04f, top - deck}, silver, 0, -.4f);
    }

    void interior() {
        auto a = group("Floors and partitions", rooms);
        a.as(base).box({0, 0, -.42f}, {2 * x - .06f, 2 * y - .06f, 1.f}, ashlar, .02f, -.5f);
        for (int j = 0; j <= upper; j++) {
            float z = j ? walk + ground + (j - 1) * storey : walk;
            float h = j ? storey : ground, w = 2 * x - (j ? 1.f : 1.7f), d = 2 * y - (j ? 1.f : 1.7f);
            a.box({0, 0, z + .16f}, {w, d, .06f}, oak);
            a.box({0, 0, z + h - .1f}, {w, d, .16f}, plaster);
            a.box({-.05f * x, -.1f * y, z + h / 2}, {1.f * x, .55f * y, h - .3f}, plaster, 0, -.3f);
            Rng r(seed.child("suite", j));
            for (int k = 0; k < 6; k++) {
                float u = r.range(-.8f, .8f) * x, v = r.range(-.8f, .8f) * y;
                bool across = r.chance(.5f);
                a.box({across ? u : .72f * x, across ? .6f * y : v, z + h / 2},
                      across ? Vec3{.1f, .45f * y, h - .3f} : Vec3{.4f * x, .1f, h - .3f}, plaster);
            }
            for (int k = 0; k < 24; k++) {
                float u = r.range(-.86f, .86f), v = r.range(-.86f, .86f), hgt = r.range(.7f, 1.6f);
                float len = r.range(.5f, 1.4f), tone = r.range(-.5f, .2f);
                bool front = r.chance(.6f);
                a.box({front ? u * x : x - 1.6f, front ? y - 1.6f : v * y, z + .2f + hgt / 2}, {len, .55f, hgt},
                      k % 2 ? oak : tile, .01f, tone);
            }
        }
    }

    void fireEscape() {
        auto a = group("Fire escape", escape, side(2));
        float pitch = 2 * x / 5, u0 = pitch * .5f, l = pitch + 2.f, out = 1.15f;
        for (int j = 0; j < upper; j++) {
            float z = walk + ground + j * storey + .62f;
            auto p = a.offset(u0, .1f, z);
            for (float v : {.05f, out})
                p.box({0, v, 0}, {l, .05f, .07f}, iron);
            for (int i = 0; i <= int(l / .1f); i++) {
                float u = i * .1f - l / 2;
                // Leave the stair well open.
                bool well = j % 2 ? u > -l / 2 + .6f && u < -l / 2 + 1.9f : u < l / 2 - .6f && u > l / 2 - 1.9f;
                p.box({u, well && j ? .3f : out / 2, .02f}, {.032f, well && j ? .5f : out, .012f}, iron);
            }
            for (float h : {.5f, .95f}) {
                p.rod({-l / 2, out, h}, {l / 2, out, h}, .016f, iron, 6);
                for (float t : {-1.f, 1.f})
                    p.rod({t * l / 2, 0, h}, {t * l / 2, out, h}, .016f, iron, 6);
            }
            for (int i = 0; i <= 12; i++)
                p.rod({(i / 12.f - .5f) * l, out, 0}, {(i / 12.f - .5f) * l, out, .95f}, i % 4 ? .009f : .018f, iron, 6);
            for (float t : {-1.f, 0.f, 1.f}) {
                p.rod({t * (l / 2 - .1f), out, -.03f}, {t * (l / 2 - .1f), -.08f, -.95f}, .02f, iron, 6);
                p.box({t * (l / 2 - .1f), out / 2, -.05f}, {.05f, out, .05f}, iron);
            }
            if (j + 1 == upper) {
                for (float t : {-.21f, .21f})
                    p.pipe({{t, .25f, 0}, {t, .25f, storey + 1.35f}, {t, -.7f, storey + 1.35f}, {t, -.7f, storey - .3f}}, .018f, iron, .2f, 6);
                for (float h = .3f; h < storey + 1.2f; h += .31f)
                    p.rod({-.21f, .25f, h}, {.21f, .25f, h}, .011f, iron, 6);
                continue;
            }
            float t = j % 2 ? -1.f : 1.f;
            Vec3 lo{-t * (l / 2 - 1.9f), .84f, .02f}, hi{t * (l / 2 - 1.f), .84f, storey + .02f};
            std::swap(lo.x, hi.x);
            lo.x = t * -1.15f, hi.x = t * (l / 2 - 1.85f);
            for (float v : {-.27f, .27f}) {
                p.rod(lo + Y * v, hi + Y * v, .026f, iron, 6);
                p.rod(lo + Y * v + Z * .85f, hi + Y * v + Z * .85f, .014f, iron, 6);
                for (int k = 0; k <= 4; k++) {
                    Vec3 q = lerp(lo, hi, k / 4.f) + Y * v;
                    p.rod(q, q + Z * .85f, .01f, iron, 6);
                }
            }
            for (int k = 1; k < 17; k++)
                p.box(lerp(lo, hi, k / 17.f), {.2f, .52f, .02f}, iron);
        }
        auto d = a.offset(u0 - l / 2 + .5f, 1.05f, walk + 2.5f);
        for (float t : {-.2f, .2f})
            d.rod({t, 0, 0}, {t, 0, 3.6f}, .018f, iron, 6);
        for (float z = .2f; z < 3.5f; z += .3f)
            d.rod({-.2f, 0, z}, {.2f, 0, z}, .011f, iron, 6);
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

    void waterTank(Frame a) {
        float r = 1.62f, h = 3.35f, leg = 3.1f;
        for (float u : {-1.f, 1.f})
            for (float v : {-1.f, 1.f}) {
                Vec3 lo{u * 1.32f, v * 1.32f, 0}, hi{u * 1.12f, v * 1.12f, leg};
                a.rod(lo, hi, .075f, iron, 8);
                a.box(lo + Z * .08f, {.42f, .42f, .16f}, ashlar, .02f, -.5f);
            }
        for (int i = 0; i < 4; i++) {
            auto f = a.local(Mat4::rotation_z(i * kHalfPi));
            for (float z : {.25f, 1.65f}) {
                float w0 = lerpf(1.32f, 1.12f, z / leg), w1 = lerpf(1.32f, 1.12f, (z + 1.35f) / leg);
                f.rod({-w0, w0, z}, {w1, w1, z + 1.35f}, .018f, iron, 6);
                f.rod({w0, w0, z}, {-w1, w1, z + 1.35f}, .018f, iron, 6);
                f.rod({-w1, w1, z + 1.37f}, {w1, w1, z + 1.37f}, .045f, iron, 6);
            }
        }
        for (int i = -2; i <= 2; i++)
            a.box({0, i * .56f, leg + .08f}, {3.2f, .13f, .2f}, iron);
        for (int i = -7; i <= 7; i++) {
            float w = 2 * std::sqrt(std::max(.1f, 1.75f * 1.75f - i * i * .0529f));
            a.box({i * .23f, 0, leg + .23f}, {.215f, w, .09f}, cedar, .008f, .1f * std::sin(i * 7.f));
        }
        constexpr int staves = 46;
        for (int i = 0; i < staves; i++) {
            Rng q(seed.child("stave", i));
            float tone = q.range(-.5f, .35f), dz = q.range(-.012f, .02f);
            auto s = a.local(Mat4::rotation_z(i * kTwoPi / staves)).offset(0, r - .03f, leg + .28f);
            auto plank = grid(1, 10, cedar, tank, [&](float u, float v, SurfaceAttrs &t) {
                float leak = saturate(fbm(phase + Vec3{i * .4f, 0, v * 2}, 3) + .35f - v * .5f);
                t.color_jitter = clampf(tone - .8f * wear * leak, -1, 1);
                t.wear = wear * leak;
                t.moisture = leak * .5f;
                return Vec3{(.5f - u) * (kTwoPi * r / staves - .005f), .03f, v * h + dz};
            });
            append_mesh(s.m, plank, s.xf);
        }
        a.cone(leg + .3f, r - .02f, r - .02f, h - .05f, dark, 46);
        for (int i = 0; i < 11; i++) {
            float z = leg + .42f + h * .93f * std::pow(i / 10.f, 1.35f);
            a.rim(z, r + .022f, .024f, .022f, i % 3 ? iron : rust, 46);
            auto lug = a.local(Mat4::rotation_z(i * 1.1f));
            lug.box({0, r + .04f, z + .01f}, {.12f, .05f, .05f}, iron, .008f);
        }
        float top = leg + .28f + h, pitch = .95f, eave = r + .17f;
        for (int i = 0; i < 16; i++) {
            float p0 = kTwoPi * i / 16, p1 = kTwoPi * (i + 1) / 16;
            float tone = Rng(seed.child("sector", i)).range(-.4f, .25f);
            Vec3 tri[] = {{eave * std::cos(p0), eave * std::sin(p0), top}, {eave * std::cos(p1), eave * std::sin(p1), top},
                          {0, 0, top + pitch}};
            a.poly(tri, tar, tone);
            Vec3 low[] = {tri[1], tri[0], {0, 0, top - .01f}};
            a.poly(low, cedar);
            a.rod(tri[0] + Z * .012f, tri[2] + Z * .012f, .016f, iron, 6);
        }
        a.cone(top + pitch - .06f, .17f, .02f, .26f, zinc, 16);
        a.rod({0, 0, .05f}, {0, 0, leg}, .14f, zinc, 16);
        a.rod({.4f, 0, .05f}, {.4f, 0, leg}, .05f, rust, 10);
        for (float t : {-.2f, .2f})
            a.pipe({{t, r + .17f, 0}, {t, r + .17f, top + .05f}, {t, r - .5f, top + .45f}}, .02f, iron, .1f, 6);
        for (float z = .3f; z < top; z += .31f)
            a.rod({-.2f, r + .17f, z}, {.2f, r + .17f, z}, .012f, iron, 6);
    }

    void skylight(Frame a, float l, float w) {
        a.box({0, 0, .2f}, {l + .1f, w + .1f, .44f}, zinc, .012f, -.4f);
        a.box({0, 0, .425f}, {l - .1f, w - .1f, .01f}, plaster, 0, -.6f);
        float rise = .3f * w;
        int n = int(l / .52f);
        for (float t : {-1.f, 1.f}) {
            auto f = a.local(Mat4::rotation_z(t < 0 ? kPi : 0));
            Vec3 lo{0, w / 2, .43f}, hi{0, 0, .43f + rise};
            for (int i = 0; i <= n; i++) {
                float u = (float(i) / n - .5f) * l;
                f.rod(lo + Vec3{u, 0, .01f}, hi + Vec3{u, 0, .01f}, .018f, iron, 6);
                if (i == n) break;
                float v = u + l / n;
                Vec3 q[] = {{v, lo.y, lo.z}, {u, lo.y, lo.z}, {u, 0, hi.z}, {v, 0, hi.z}};
                f.poly(q, wired);
            }
            auto g = a.local(Mat4::rotation_z(t * kHalfPi)).offset(0, l / 2, 0);
            Vec3 gable[] = {{w / 2, 0, .43f}, {-w / 2, 0, .43f}, {0, 0, .43f + rise}};
            std::swap(gable[0], gable[1]);
            std::swap(gable[0], gable[1]);
            g.poly(gable, zinc, -.4f);
        }
        a.rod({-l / 2 - .03f, 0, .45f + rise}, {l / 2 + .03f, 0, .45f + rise}, .045f, zinc, 8);
        for (float u : {-.28f, .28f})
            a.offset(u * l, 0, .44f + rise).cone(0, .13f, .16f, .2f, zinc, 14);
    }

    void brickBox(Frame a, const char *tag, float w, float d, float h) {
        for (int s = 0; s < 4; s++) {
            bool e = s % 2;
            auto f = a.local(Mat4::rotation_z(-s * kHalfPi) * at(0, (e ? w : d) / 2, 0));
            bond(f, seed.child(tag, s), e ? d - .08f : w, h, 2);
        }
        a.as(cover).box({0, 0, h - .05f}, {w - .1f, d - .1f, .1f}, tar);
        for (float t : {-1.f, 1.f}) {
            int n = std::max(1, int(w / .6f)), k = std::max(1, int(d / .6f));
            for (int i = 0; i < n; i++)
                a.as(cover).box({((i + .5f) / n - .5f) * w, t * (d / 2 - .1f), h + .04f}, {w / n - .01f, .32f, .1f}, tile, .025f, .3f * std::sin(i * 3.f));
            for (int i = 0; i < k; i++)
                a.as(cover).box({t * (w / 2 - .1f), ((i + .5f) / k - .5f) * d, h + .045f}, {.32f, d / k - .01f, .1f}, tile, .025f, .3f * std::sin(i * 5.f));
        }
    }

    void roof() {
        auto a = group("Roof field", cover, at(0, 0, deck));
        a.box({0, 0, -.06f}, {2 * x - .3f, 2 * y - .3f, .2f}, tar);
        membrane(a.offset(0, 0, .05f), {-x + .3f, -y + .3f}, {x - .3f, y - .3f}, silver, 8, .92f);
        for (int s : {0, 1}) {
            auto f = a.local(side(s));
            f.box({0, -.32f, .72f}, {2 * half(s) - .4f, .3f, 1.5f}, silver, 0, -.35f);
            f.box({0, -.3f, 1.49f}, {2 * half(s), .42f, .05f}, zinc, .008f, -.4f);
        }
        a.box({x + .36f, y + .36f, 1.5f}, {1.3f, 1.3f, .05f}, zinc, .01f, -.5f);
        // Mopped tar repairs at seams, corners and every penetration.
        for (int i = 0; i < 30; i++) {
            Rng r(seed.child("tar", i));
            float u = r.range(-x + 1, x - 1), v = r.range(-y + 1, y - 1), l = r.range(.3f, 1.7f), w = r.range(.16f, .5f);
            float turn = r.chance(.5f) ? 0 : kHalfPi;
            std::vector<Vec3> blob;
            for (int k = 0; k < 18; k++) {
                float p = kTwoPi * k / 18, q = 1 + .13f * std::sin(3 * p + i) + r.range(-.07f, .07f);
                float cx = std::copysign(std::pow(std::abs(std::cos(p)), .45f), std::cos(p));
                float cy = std::copysign(std::pow(std::abs(std::sin(p)), .45f), std::sin(p));
                blob.push_back({cx * l * q, cy * w * q, 0});
            }
            a.offset(u, v, .068f + .0008f * i + env.snow_load * .12f).local(Mat4::rotation_z(turn + .1f * std::sin(i * 3.f))).poly(blob, tar, .3f * std::sin(i * 7.f));
        }
        waterTank(a.as(tank).offset(4.9f, -3.9f, .05f));
        skylight(a.as(lights).offset(-6.2f, 2.9f, .05f), 3.7f, 1.9f);
        skylight(a.as(lights).offset(-1.1f, 2.9f, .05f), 3.7f, 1.9f);

        auto b = a.as(walls).offset(-1.7f, -3.1f, .05f);
        brickBox(b, "bulkhead", 4.2f, 3.4f, 3.15f);
        b.as(entry).box({.9f, 1.75f, 1.12f}, {1.05f, .08f, 2.12f}, iron, .01f, .4f);
        b.as(entry).box({.9f, 1.74f, 1.12f}, {1.2f, .07f, 2.28f}, ashlar, .01f, -.3f);
        b.as(entry).box({1.26f, 1.81f, 1.1f}, {.05f, .05f, .16f}, zinc);
        for (int i = 0; i < 8; i++)
            b.as(plant).local(at(-1.05f, 1.73f, 1.65f + i * .11f) * Mat4::rotation_x(-.65f)).box({}, {.95f, .13f, .012f}, zinc, 0, -.5f);
        b.as(plant).box({-1.05f, 1.7f, 2.05f}, {1.05f, .05f, 1.f}, dark);
        b.as(plant).offset(-.9f, -.4f, 3.12f).cone(0, .24f, .24f, .5f, zinc, 18);
        b.as(plant).offset(-.9f, -.4f, 3.6f).cone(0, .37f, .1f, .24f, zinc, 18);

        for (int k = 0; k < 2; k++) {
            auto c = a.as(walls).offset(-x + .95f, -4.6f + k * 5.2f, .05f);
            brickBox(c, k ? "north stack" : "south stack", .74f, 1.15f, 2.15f);
            for (float v : {-.27f, .27f}) {
                c.as(cover).offset(0, v, 2.1f).cone(0, .17f, .13f, .5f, tile, 16);
                c.as(cover).offset(0, v, 2.595f).cone(0, .1f, .1f, .01f, dark, 16);
            }
        }
        auto p = a.as(plant).offset(0, 0, .05f);
        for (int k = 0; k < 3; k++) {
            auto c = p.offset(3.5f + k * 1.75f, 3.2f + .2f * std::sin(k * 4.f), 0);
            for (float v : {-.35f, .35f})
                c.box({0, v, .06f}, {1.2f, .1f, .12f}, cedar);
            c.box({0, 0, .55f}, {.98f, .98f, .84f}, enamel, .03f, k * .12f - .1f);
            for (int s = 0; s < 4; s++) {
                auto g = c.local(Mat4::rotation_z(s * kHalfPi));
                g.box({0, .49f, .54f}, {.84f, .015f, .7f}, dark);
                for (int i = 0; i < 9; i++)
                    g.box({0, .5f, .24f + i * .076f}, {.86f, .02f, .024f}, enamel);
            }
            fan(c.offset(0, 0, .97f), .4f, enamel, zinc);
            c.pipe({{-.5f, .2f, .25f}, {-.8f, .2f, .25f}, {-.8f, .2f, .06f}, {-.8f, -1.6f, .06f}}, .03f, tar, .08f, 8);
        }
        for (int i = 0; i < 8; i++) {
            Rng r(seed.child("soil stack", i));
            float u = r.range(-x + 2, x - 2), v = i % 2 ? r.range(.2f, 1.1f) : r.range(5.4f, 6.8f), h = r.range(.4f, .9f);
            p.offset(u, v, 0).cone(0, .14f, .07f, .12f, tar, 14);
            p.offset(u, v, 0).cone(.05f, .055f, .055f, h, i % 3 ? rust : zinc, 12);
        }
        auto e = p.offset(7.7f, .3f, 0);
        e.box({0, 0, .15f}, {.9f, .9f, .3f}, zinc, .01f, -.3f);
        e.cone(.3f, .34f, .3f, .3f, zinc, 24);
        e.cone(.58f, .5f, .44f, .3f, zinc, 24);
        e.cone(.88f, .44f, .1f, .12f, zinc, 24);
    }

    void site() {
        CutoutVolume pad;
        pad.center = {.7f, .7f, 0};
        pad.half_extents = {x + 2.7f, y + 2.7f, 1};
        pad.blend_width = 3;
        asset.cutouts.push_back(pad);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 55;
        hint.slope_deg = .4f;
        hint.relief_amplitude = .1f;
        hint.ground_material = mat_id(B::AsphaltWeathered);
        hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.preferred_target_z = .48f * deck;
        hint.preferred_camera_dist = 40;

        auto a = group("Sidewalk, curb and street furniture", street);
        float w = 3.4f, bx = x + w, by = y + w, ax = -x - .2f, ay = -y - 1.5f;
        a.box({(ax + bx) / 2, (ay + by) / 2, -.2f}, {bx - ax, by - ay, .52f}, concrete, .02f);
        auto flag = [&](float u, float v, float l, float d, int id) {
            Rng r(seed.child("flag", id));
            float tone = r.range(-.4f, .35f), tx = r.range(-.003f, .003f), ty = r.range(-.003f, .003f);
            a.local(at(u, v, .1f) * Mat4::rotation_x(tx) * Mat4::rotation_y(ty)).box({}, {l - .014f, d - .014f, .13f}, cast, .009f, tone);
        };
        int n = int((bx - ax) / 1.55f), id = 0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < 2; j++)
                flag(ax + (i + .5f) * (bx - ax) / n, y + .02f + (j + .5f) * 1.6f, (bx - ax) / n, 1.6f, id++);
        n = int((y - ay) / 1.55f);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < 2; j++)
                flag(x + .02f + (j + .5f) * 1.6f, ay + (i + .5f) * (y - ay) / n, 1.6f, (y - ay) / n, id++);
        for (float u = ax + .9f; u < bx; u += 1.8f)
            a.box({u, by - .08f, .06f}, {1.785f, .17f, .26f}, ashlar, .02f, .3f * std::sin(u * 5));
        for (float v = ay + .9f; v < by; v += 1.8f)
            a.box({bx - .08f, v, .06f}, {.17f, 1.785f, .26f}, ashlar, .02f, .3f * std::sin(v * 5));
        // Steel vault doors over the basement hoist.
        for (float t : {-1.f, 1.f}) {
            a.box({x + 1.f, -3.4f + t * .52f, .175f}, {1.5f, 1.f, .02f}, iron, .003f, .4f);
            for (int i = 0; i < 12; i++)
                a.box({x + .34f + i * .12f, -3.4f + t * .52f, .188f}, {.02f, .94f, .006f}, iron, 0, .6f);
        }
        // Cast lamp standards at the corner and mid-block.
        for (Vec2 q : {Vec2{bx - .6f, by - .6f}, Vec2{-x * .45f, by - .6f}}) {
            auto l = a.offset(q.x, q.y, .16f);
            l.cone(0, .24f, .2f, .14f, iron, 8);
            l.cone(.14f, .16f, .1f, .7f, iron, 8);
            l.cone(.84f, .13f, .11f, .07f, iron, 16);
            l.cone(.9f, .075f, .05f, 2.9f, iron, 12);
            l.cone(3.78f, .12f, .16f, .12f, iron, 16);
            l.cone(3.9f, .13f, .21f, .3f, plaster, 20);
            l.cone(4.2f, .21f, .09f, .22f, plaster, 20);
            l.cone(4.42f, .13f, .02f, .2f, iron, 16);
        }
        auto h = a.offset(-7.6f, by - .75f, .16f);
        MaterialId red = finish(mat_id(B::StandingSeamSteel), "hydrant_enamel", {.33f, .035f, .02f}, .38f, .45f);
        h.cone(0, .16f, .16f, .05f, red, 18);
        h.cone(.05f, .105f, .1f, .52f, red, 18);
        h.cone(.57f, .13f, .13f, .04f, red, 18);
        h.cone(.61f, .11f, .03f, .15f, red, 18);
        h.rod({-.19f, 0, .42f}, {.19f, 0, .42f}, .05f, red, 12);
        h.rod({0, 0, .4f}, {0, .18f, .4f}, .065f, red, 12);
        auto d = a.offset(-6.9f, -y - .8f, .07f);
        d.box({0, 0, .72f}, {1.95f, 1.1f, 1.15f}, green, .03f, .5f);
        for (int i = -3; i <= 3; i++)
            d.box({i * .28f, 0, .72f}, {.05f, 1.17f, 1.1f}, green, .008f, .3f);
        d.box({0, 0, 1.33f}, {2.f, 1.16f, .06f}, tar, .02f);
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
        kiln();
        windows();
        ornaments();
        for (int s = 0; s < 4; s++)
            formal(s) ? streetFront(s) : plainWall(s);
        interior();
        fireEscape();
        roof();
        site();
        seal([&](Vec3 p) {
            return p.z > walk && p.z < deck - .1f && std::abs(p.x) < x - .45f && std::abs(p.y) < y - .45f;
        });
        asset.estimated_mass_kg = 4. * x * y * (upper + 1) * 1320;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "historic_masonry_midrise";
    asset.category = "building.commercial";
    Midrise{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("historic_masonry_midrise", "building.commercial",
                    "Five-storey Chicago-style brick and terracotta commercial block with rooftop water tank",
                    generate)
