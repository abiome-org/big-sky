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
constexpr auto concrete = mat_id(B::WeatheredConcrete);
constexpr auto zinc = mat_id(B::GalvanizedSteel), rust = mat_id(B::RustedSteel);
constexpr auto dark = mat_id(B::DarkInterior), clear = mat_id(B::ArchitecturalGlass);
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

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

constexpr float module = 1.4f, storey = 3.5f, lobby = 7.6f;

struct Tower {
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

    float x = .5f * clampf(params.get_float("width", 28), 18, 48);
    float y = .5f * clampf(params.get_float("depth", 22), 15, 40);
    // The double-height lobby occupies the first two numbered storeys.
    int floors = std::max(2, int(clampf(params.get_float("stories", 12), 4, 24)) - 2);
    float deck = lobby + floors * storey;
    int slot = 3;           // Modules in the recessed reveal on the long elevations
    float reveal = .95f;    // Its depth

    PartId base = asset.register_part("Foundation and slabs", "building.foundation");
    PartId wall = asset.register_part("Curtain wall mullions", "building.window_frame");
    PartId panes = asset.register_part("Vision and spandrel glass", "building.glass");
    PartId rooms = asset.register_part("Office fitout", "building.interior");
    PartId hall = asset.register_part("Lobby", "building.lobby");
    PartId entry = asset.register_part("Entrance doors", "building.door");
    PartId canopy = asset.register_part("Entrance canopy", "building.awning");
    PartId cover = asset.register_part("Roof and coping", "building.roof");
    PartId crown = asset.register_part("Mechanical screen", "building.screen");
    PartId plant = asset.register_part("Central plant", "building.hvac");
    PartId access = asset.register_part("Facade access equipment", "building.davit");
    PartId plaza = asset.register_part("Granite plaza", "ground.sidewalk");
    PartId verge = asset.register_part("Planting", "vegetation.grass");

    MaterialId alum = finish(zinc, "anodized_aluminum", {.29f, .295f, .30f}, .33f, .36f);
    MaterialId steel = finish(zinc, "brushed_stainless", {.53f, .53f, .51f}, .54f, .26f);
    MaterialId graphite = finish(zinc, "graphite_frame", {.052f, .055f, .06f}, .09f, .38f);
    MaterialId shadow = finish(dark, "spandrel_backpan", {.052f, .074f, .092f}, .11f, .6f);
    MaterialId white = finish(dark, "interior_white", {.62f, .61f, .57f}, .64f, .8f);
    MaterialId shade = finish(dark, "roller_shade", {.42f, .41f, .37f}, .5f, .85f);
    MaterialId carpet = finish(dark, "carpet_tile", {.07f, .075f, .085f}, .16f, .95f);
    MaterialId walnut = finish(mat_id(B::WeatheredTimber), "walnut_veneer", {.17f, .088f, .043f}, .36f, .42f);
    MaterialId stone = finish(mat_id(B::SierraGranite), "flamed_granite", {.31f, .3f, .285f}, .33f, .72f);
    MaterialId basalt = finish(mat_id(B::SierraGranite), "honed_basalt", {.085f, .085f, .084f}, .1f, .5f);
    MaterialId enamel = finish(mat_id(B::StandingSeamSteel), "plant_enamel", {.46f, .465f, .45f}, .5f, .46f);
    MaterialId rubber = finish(dark, "epdm_walkway", {.055f, .054f, .05f}, .07f, .86f);
    MaterialId yellow = finish(mat_id(B::StandingSeamSteel), "safety_yellow", {.66f, .36f, .025f}, .62f, .45f);
    MaterialId ply = sheet("pvc_membrane", {.46f, .455f, .43f}, .5f, .68f);
    MaterialId lowE = glazing("blue_grey_low_e", {.36f, .49f, .55f}, .13f, 2.05f);
    MaterialId ceramic = glazing("spandrel_frit", {.4f, .53f, .6f}, .16f, 2.15f);
    MaterialId ultra = glazing("low_iron_lobby", {.82f, .87f, .86f}, .7f, 1.52f);

    Mat4 side(int i, float out = 0) const {
        return Mat4::rotation_z(-i * kHalfPi) * at(0, (i % 2 ? x : y) + out, 0);
    }
    float half(int i) const { return i % 2 ? y : x; }
    int modules(int i) const {
        int n = int(std::round(2 * half(i) / module));
        return i % 2 ? n : n | 1; // An odd count centres the reveal.
    }
    bool recessed(int i, int k, int n) const { return i % 2 == 0 && std::abs(2 * k + 1 - n) < slot; }

    std::vector<size_t> units{};
    size_t rail = 0, fin = 0;
    // Unitized panel: lower spandrel over an insulated back pan, vision
    // light above, one shared mullion, and a roller shade behind.
    void unitized() {
        constexpr float drops[] = {0, .12f, .34f, .52f, .78f, 1, -1}; // Last: storm boarding
        for (float drop : drops) {
            Prototype p;
            p.name = "Unitized curtain wall panel";
            Frame a{p.meshes.emplace_back(), wall};
            float h = storey, w = module;
            a.box({-w / 2, .035f, h / 2}, {.062f, .2f, h - .012f}, alum, .004f);
            a.box({-w / 2, .137f, h / 2}, {.05f, .012f, h - .012f}, steel, .002f);
            for (float s : {-1.f, 1.f})
                a.box({-w / 2 + s * .034f, .008f, h / 2}, {.01f, .02f, h}, graphite);
            a.box({0, .012f, .02f}, {w - .06f, .09f, .062f}, alum, .004f);
            a.box({0, .012f, 1.02f}, {w - .06f, .09f, .062f}, alum, .004f);
            a.box({0, .055f, .058f}, {w - .06f, .008f, .012f}, graphite);
            a.box({0, .055f, .982f}, {w - .06f, .008f, .012f}, graphite);
            a.box({0, -.125f, .52f}, {w - .05f, .05f, .96f}, shadow);
            a.box({0, -.2f, 1.05f}, {w, .22f, .03f}, white);
            a.as(panes).offset(0, 0, .05f).pane(w - .062f, .94f, ceramic);
            if (drop < 0)
                a.box({0, .01f, 1.05f + (h - 1.08f) / 2}, {w - .07f, .018f, h - 1.1f}, mat_id(B::WeatheredTimber), .003f);
            else
                a.as(panes).offset(0, 0, 1.05f).pane(w - .062f, h - 1.08f, lowE);
            auto r = a.as(rooms);
            r.box({0, -.17f, h - .06f}, {w - .06f, .09f, .1f}, white);
            if (drop > 0) {
                float l = drop * 2.36f;
                r.box({0, -.16f, h - .1f - l / 2}, {w - .1f, .006f, l}, shade);
                r.box({0, -.16f, h - .1f - l}, {w - .1f, .018f, .03f}, alum);
            }
            units.push_back(repeat(std::move(p)));
        }
        Prototype p;
        p.name = "Parapet panel";
        Frame a{p.meshes.emplace_back(), wall};
        a.box({-module / 2, .035f, .57f}, {.062f, .2f, 1.14f}, alum, .004f);
        a.box({-module / 2, .137f, .57f}, {.05f, .012f, 1.14f}, steel, .002f);
        a.box({0, .012f, .02f}, {module - .06f, .09f, .062f}, alum, .004f);
        a.box({0, -.125f, .57f}, {module, .05f, 1.13f}, shadow);
        a.as(panes).offset(0, 0, .05f).pane(module - .062f, 1.07f, ceramic);
        rail = repeat(std::move(p));
        Prototype q;
        q.name = "Projecting stainless fin";
        Frame f{q.meshes.emplace_back(), wall};
        f.box({0, .3f, storey / 2}, {.036f, .34f, storey - .016f}, steel, .004f);
        f.box({0, .478f, storey / 2}, {.07f, .02f, storey - .016f}, steel, .004f);
        fin = repeat(std::move(q));
    }

    // Tenancies share a blind habit; individual desks depart from it.
    size_t panel(int s, int floor, int k) const {
        Rng r(seed.child("shade", s).child(floor).child(k));
        float tenant = value_noise(phase + Vec3{k * .19f, floor * .9f + s * 13.f, 4});
        float v = r.uniform();
        float mood = saturate(1.5f * tenant - .45f + .5f * (v - .5f));
        if (r.chance(.12f)) mood = r.uniform();
        if (Rng(seed.child("gust", s).child(floor).child(k)).chance(.3f * env.wind_damage)) return units.back();
        return units[std::min(5, int(mood * 6))];
    }

    void skin() {
        for (int s = 0; s < 4; s++) {
            int n = modules(s);
            float w = 2 * half(s) / n;
            for (int k = 0; k < n; k++) {
                bool in = recessed(s, k, n);
                float u = (k + .5f) * w - half(s);
                for (int j = 0; j <= floors; j++) {
                    Rng r(seed.child("pane", s).child(j).child(k));
                    // Milliradians of installation error break up the reflected horizon.
                    float yaw = r.normal(0, .0035f), pitch = r.normal(0, .003f);
                    float tone = r.range(.9f, 1.08f);
                    Mat4 xf = side(s, in && j < floors ? -reveal : 0) * at(u, 0, lobby + j * storey) *
                              Mat4::rotation_z(yaw) * Mat4::rotation_x(pitch) *
                              Mat4::scale({w / module, 1, 1});
                    place(j == floors ? rail : panel(s, j, k), xf, tone);
                    if (j < floors && !in && k && k % 2 == 0 && !recessed(s, k - 1, n))
                        place(fin, side(s) * at(u - w / 2, 0, lobby + j * storey));
                }
            }
        }
        auto a = group("Corner posts, reveals and soffit edge", wall);
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f})
                for (int j = 0; j < floors; j++)
                    a.box({sx * (x + .045f), sy * (y + .045f), lobby + (j + .5f) * storey},
                          {.19f, .19f, storey - .014f}, alum, .012f);
        for (int s : {0, 2}) {
            int n = modules(s);
            float w = 2 * half(s) / n, e = slot * w / 2;
            auto f = a.local(side(s));
            for (float t : {-1.f, 1.f})
                for (int j = 0; j < floors; j++) {
                    float z = lobby + j * storey;
                    f.box({t * (e + .03f), -reveal / 2 + .06f, z + 1.76f}, {.06f, reveal + .1f, 3.48f}, alum,
                          .006f);
                    f.box({t * (e + .02f), -reveal / 2 + .06f, z + 1.02f}, {.07f, reveal + .11f, .03f}, alum);
                }
        }
        for (int s = 0; s < 4; s++) {
            auto f = a.local(side(s));
            f.box({0, .05f, lobby - .11f}, {2 * half(s) + .36f, .26f, .26f}, alum, .012f);
            f.box({0, .17f, lobby - .23f}, {2 * half(s) + .4f, .05f, .05f}, steel, .008f);
        }
    }

    void interior() {
        auto a = group("Floor plates, core and ceilings", rooms);
        float cx = .52f * x, cy = .36f * y;
        for (int j = 0; j < floors; j++) {
            float z = lobby + j * storey;
            float w = 2 * x - .7f, d = 2 * y - .7f - 2 * reveal;
            // Slab and ceiling form the dark band behind the spandrel.
            a.as(base).box({0, 0, z + .41f}, {w, d, .7f}, concrete);
            a.box({0, 0, z + .77f}, {w - .1f, d - .1f, .02f}, carpet);
            a.box({0, 0, z + .04f}, {w - .1f, d - .1f, .02f}, white);
            float e = module * slot / 2 + .2f, l = x - .35f - e;
            for (float sx : {-1.f, 1.f})
                for (float sy : {-1.f, 1.f}) {
                    Vec3 p{sx * (e + l / 2), sy * (y - .35f - reveal / 2), z};
                    a.as(base).box(p + Z * .41f, {l, reveal, .7f}, concrete);
                    a.box(p + Z * .77f, {l, reveal, .02f}, carpet);
                    a.box(p + Z * .04f, {l, reveal, .02f}, white);
                }
            a.box({0, 0, z + 2.12f}, {2 * cx, 2 * cy, 2.74f}, j % 3 == 1 ? walnut : white);
            for (float sx : {-1.f, 1.f})
                a.box({sx * cx, 0, z + 1.85f}, {.05f, 1.6f, 2.1f}, graphite);
            Rng r(seed.child("fitout", j));
            for (int k = 0; k < 7; k++) {
                bool lengthwise = r.chance(.5f);
                float u = r.range(-.9f, .9f), v = r.range(.35f, 1), t = r.chance(.5f) ? 1 : -1;
                if (lengthwise)
                    a.box({t * (cx + v * (x - 1 - cx) / 2), u * (y - 2), z + 2.12f}, {v * (x - 1 - cx), .1f, 2.72f},
                          k % 3 ? white : shade);
                else
                    a.box({u * (x - 1.5f), t * (cy + v * (y - 2.2f - cy) / 2), z + 2.12f},
                          {.1f, v * (y - 2.2f - cy), 2.72f}, k % 3 ? white : walnut);
            }
        }
        for (int i = -2; i <= 2; i++)
            for (int k = -1; k <= 1; k++) {
                if (!k && std::abs(i) < 2) continue;
                a.offset(i * (x - .9f) / 2, k * (y - 1.9f), lobby).cone(0, .4f, .4f, deck - lobby, white, 24);
            }

        Prototype p;
        p.name = "Workstation";
        Frame d{p.meshes.emplace_back(), rooms};
        d.box({0, 0, .73f}, {1.55f, .74f, .03f}, white, .004f);
        d.box({0, .37f, .9f}, {1.55f, .03f, .5f}, carpet);
        for (float s : {-1.f, 1.f})
            d.box({s * .7f, 0, .36f}, {.05f, .6f, .7f}, graphite);
        d.box({.1f, .2f, 1.05f}, {.62f, .03f, .36f}, dark);
        d.box({0, -.62f, .46f}, {.5f, .48f, .08f}, graphite, .02f);
        d.box({0, -.84f, .8f}, {.46f, .06f, .56f}, graphite, .02f);
        size_t desk = repeat(std::move(p));
        for (int j = 0; j < floors; j++)
            for (int s = 0; s < 4; s++) {
                Rng r(seed.child("desks", j).child(s));
                for (float u = -half(s) + 2.6f; u < half(s) - 2; u += 1.75f) {
                    if (r.chance(.34f)) continue;
                    place(desk, side(s, -2.25f) * at(u, 0, lobby + j * storey + .78f) *
                                    Mat4::rotation_z(r.chance(.4f) ? kHalfPi : 0));
                }
            }
    }

    // Lobby glass sits well inside the column line beneath a metal soffit.
    void ground() {
        auto a = group("Podium and lobby", base);
        a.box({0, 0, -.42f}, {2 * x + .3f, 2 * y + .3f, .96f}, concrete, .02f);
        a.box({0, 0, .075f}, {2 * x + .1f, 2 * y + .1f, .05f}, stone);
        float back = y - .7f, front = y - 3.1f, w = x - 1.9f, z0 = .1f, top = lobby - .34f;
        auto h = a.as(hall);
        h.box({0, 0, top + .06f}, {2 * x - .2f, 2 * y - .2f, .1f}, alum);
        for (float u = -x + .7f; u < x; u += module)
            h.box({u, 0, top + .005f}, {.016f, 2 * y - .3f, .02f}, dark);
        for (float v = -y + 1.4f; v < y; v += module)
            h.box({0, v, top + .005f}, {2 * x - .3f, .016f, .02f}, dark);
        for (float u = -x + 1.4f; u < x - .7f; u += 2 * module)
            for (float v : {y - .9f, y - 2.3f}) {
                h.offset(u, v, top - .03f).cone(0, .11f, .11f, .05f, steel, 20);
                h.offset(u, v, top - .035f).cone(0, .085f, .085f, .01f, white, 20);
            }
        h.box({0, (front - back) / 2, z0 + .012f}, {2 * w, front + back, .024f}, basalt);
        h.box({0, -1.2f, lobby / 2}, {1.05f * x, .8f * y, lobby - .4f}, walnut);
        for (int i = -3; i <= 3; i++) {
            h.box({i * 2.f, -1.2f + .4f * y + .02f, 1.25f}, {1.16f, .06f, 2.3f}, steel, .006f);
            h.box({i * 2.f, -1.2f + .4f * y + .055f, 1.25f}, {.012f, .01f, 2.26f}, dark);
        }
        for (int i = 0; i < 9; i++)
            h.box({0, -1.2f + .4f * y + .02f, 2.9f + i * .47f}, {1.05f * x, .03f, .025f}, graphite);
        h.box({5.2f, 4.2f, .66f}, {3.6f, .8f, 1.1f}, basalt, .02f);
        h.box({5.2f, 4.2f, 1.24f}, {3.8f, 1.f, .06f}, white, .01f);
        for (float s : {-1.f, 1.f}) {
            h.box({s * 7.6f, 5.2f, .36f}, {2.2f, .85f, .42f}, graphite, .06f);
            h.box({s * 7.6f, 4.86f, .68f}, {2.2f, .2f, .5f}, graphite, .06f);
        }
        for (int i = -4; i <= 4; i++) {
            float z = 4.7f + .45f * std::sin(i * 2.1f);
            h.rod({i * 1.2f, 5.1f, z}, {i * 1.2f, 5.1f, top}, .008f, graphite, 6);
            h.offset(i * 1.2f, 5.1f, z - .5f).cone(0, .13f, .13f, .5f, white, 20);
        }

        for (int s = 0; s < 4; s++) {
            float out = s == 0 ? front : s == 2 ? back : w;
            float lo = s % 2 ? (s == 1 ? -front : -back) : -w;
            float hi = s % 2 ? (s == 1 ? back : front) : w;
            auto f = a.as(wall).local(Mat4::rotation_z(-s * kHalfPi) * at(0, out, z0));
            if (s == 2) {
                f.box({0, -.15f, top / 2}, {2 * w, .3f, top}, basalt);
                for (int i = 0; i < 15; i++)
                    for (int j = 0; j < 5; j++)
                        f.box({((i + .5f) / 15 - .5f) * 2 * w, .02f, (j + .5f) * top / 5},
                              {2 * w / 15 - .012f, .05f, top / 5 - .012f}, stone, .004f,
                              .12f * std::sin(i * 5.3f + j * 2.7f));
                f.as(entry).box({-5, .06f, 1.3f}, {2.f, .08f, 2.5f}, enamel, .01f);
                f.as(entry).box({4.4f, .06f, 1.9f}, {4.2f, .08f, 3.7f}, enamel, .01f);
                for (int i = 1; i < 10; i++)
                    f.as(entry).box({4.4f, .105f, i * .37f}, {4.1f, .014f, .03f}, graphite);
                f.box({-1.5f, .07f, 5.3f}, {4.8f, .06f, 2.f}, dark);
                for (int i = 0; i < 16; i++)
                    f.offset(-1.5f, .1f, 4.36f + i * .125f)
                        .local(Mat4::rotation_x(-.6f))
                        .box({}, {4.8f, .12f, .012f}, alum);
                continue;
            }
            int n = int(std::round((hi - lo) / 2.1f));
            float p = (hi - lo) / n;
            for (int i = 0; i <= n; i++) {
                float u = lo + i * p;
                f.box({u, -.12f, top / 2}, {.06f, .26f, top}, graphite, .004f);
                f.box({u, .02f, top / 2}, {.07f, .03f, top}, steel, .004f);
                if (i == n) break;
                bool door = s == 0 && std::abs(u + p / 2) < 4;
                for (auto [z, h] : {std::pair{door ? 2.75f : .12f, door ? .95f : 3.58f}, {3.75f, top - 3.8f}})
                    f.as(panes).offset(u + p / 2, 0, z).pane(p - .06f, h, ultra);
            }
            for (float z : {.05f, 3.72f, top - .03f})
                if (s || z > 1)
                    f.box({(lo + hi) / 2, -.06f, z}, {hi - lo, .14f, .08f}, graphite, .004f);
                else
                    for (float t : {-1.f, 1.f})
                        f.box({t * (w + 4) / 2, -.06f, z}, {w - 4, .14f, .08f}, graphite, .004f);
            if (!s) doors(f.as(entry));
        }
        // Stainless column jackets have shadow joints at the panel splices.
        for (int i = -2; i <= 2; i++)
            for (int k = -1; k <= 1; k++) {
                if ((!k && std::abs(i) < 2) || (!i && k == 1)) continue; // Keep the doors clear.
                auto c = h.offset(i * (x - .9f) / 2, k * (y - .9f), .1f);
                for (int j = 0; j < 3; j++)
                    c.cone(.16f + j * 2.36f, .43f, .43f, 2.345f, steel, 40);
                c.cone(0, .41f, .41f, top, dark, 24);
                c.cone(0, .47f, .47f, .15f, basalt, 40);
            }
        // Entrance canopy: tapered outriggers, laminated glass, rod hangers.
        auto c = a.as(canopy).offset(0, front, 4.1f);
        float reach = 6.1f, span = 9.6f;
        for (int i = -3; i <= 3; i++) {
            Vec2 blade[] = {{0, -.16f}, {reach, .02f}, {reach, .1f}, {0, .1f}};
            c.offset(i * span / 6, 0, 0).extrude(blade, .06f, graphite);
            if (i % 2 == 0) continue;
            Vec3 lo{i * span / 6, 2.9f, .12f}, hi{i * span / 6, .1f, 2.7f};
            c.rod(lo, hi, .016f, steel);
            c.rod(lerp(lo, hi, .1f), lerp(lo, hi, .2f), .028f, steel);
        }
        for (float v = .1f; v <= reach; v += (reach - .2f) / 4)
            c.box({0, v, .06f}, {span + .06f, .06f, .09f}, graphite, .004f);
        c.box({0, reach + .03f, .05f}, {span + .2f, .09f, .22f}, steel, .012f);
        for (float t : {-1.f, 1.f})
            c.box({t * (span / 2 + .06f), reach / 2, .05f}, {.09f, reach, .22f}, steel, .012f);
        for (int i = -3; i < 3; i++)
            for (int j = 0; j < 4; j++) {
                float q = (reach - .2f) / 4;
                c.as(panes)
                    .offset((i + .5f) * span / 6, .1f + j * q + .02f, .13f)
                    .local(Mat4::rotation_x(-kHalfPi))
                    .pane(span / 6 - .03f, q - .04f, ceramic);
            }
    }

    void doors(Frame f) {
        for (float s : {-1.f, 1.f}) {
            for (int i = 0; i < 2; i++) {
                auto d = f.offset(s * (2.15f + i * .96f), 0, 0);
                d.as(panes).offset(0, 0, .2f).pane(.82f, 2.3f, ultra);
                for (float u : {-.45f, .45f})
                    d.box({u, 0, 1.3f}, {.06f, .06f, 2.6f}, steel, .004f);
                d.box({0, 0, .1f}, {.86f, .06f, .2f}, steel, .004f);
                d.box({0, 0, 2.58f}, {.86f, .06f, .1f}, steel, .004f);
                float g = i ? -.36f : .36f;
                d.pipe({{s * g, 0, .8f}, {s * g, .09f, .8f}, {s * g, .09f, 1.6f}, {s * g, 0, 1.6f}}, .016f,
                       steel, .03f);
            }
        }
        // A three-wing revolving door between the swing leaves.
        auto r = f.offset(0, 0, 0);
        for (float z : {0.f, 2.5f})
            r.rim(z, 1.34f, .08f, z > 0 ? .3f : .04f, steel, 48);
        r.cone(2.74f, 1.34f, 1.34f, .05f, graphite, 48);
        r.rod({0, 0, 0}, {0, 0, 2.6f}, .045f, steel);
        for (int i = 0; i < 3; i++) {
            auto q = r.local(Mat4::rotation_z(.35f + i * kTwoPi / 3)).offset(.64f, 0, 0);
            q.as(panes).offset(0, 0, .2f).pane(1.1f, 2.2f, ultra);
            q.box({0, 0, .12f}, {1.16f, .05f, .16f}, steel);
            q.box({0, 0, 2.44f}, {1.16f, .05f, .1f}, steel);
            q.box({.58f, 0, 1.3f}, {.05f, .05f, 2.4f}, steel);
        }
        for (int i = 0; i < 24; i++) {
            float phi = kTwoPi * (i + .5f) / 24;
            if (std::abs(std::cos(phi)) < .55f) continue;
            r.as(panes)
                .local(Mat4::rotation_z(phi - kHalfPi))
                .offset(0, 1.3f, .04f)
                .pane(2 * 1.3f * std::tan(kPi / 24), 2.46f, ultra);
        }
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
        auto a = group("Main roof", cover, at(0, 0, deck));
        a.box({0, 0, .1f}, {2 * x - .3f, 2 * y - .3f, .2f}, rubber);
        membrane(a.offset(0, 0, .215f), {-x + .16f, -y + .16f}, {x - .16f, y - .16f}, ply, 5.5f, 1.95f);
        for (int s = 0; s < 4; s++) {
            auto f = a.local(side(s));
            float w = 2 * half(s);
            int n = int(w / 2.8f);
            for (int i = 0; i < n; i++) {
                float u = ((i + .5f) / n - .5f) * w;
                f.box({u, -.13f, 1.165f}, {w / n - .006f, .5f, .035f}, alum, .004f, .1f * std::sin(i * 9.f));
                f.box({u, .125f, 1.12f}, {w / n - .006f, .014f, .11f}, alum, .003f);
                f.box({u, -.37f, 1.1f}, {w / n - .006f, .014f, .15f}, alum, .003f);
            }
            f.box({0, -.3f, .66f}, {w - .6f, .05f, .98f}, ply, 0, -.3f);
            // Pavers form a maintenance path outside the screen.
            for (float u = -half(s) + 1.1f; u < half(s) - 1.9f; u += .62f) {
                float jitter = .22f * std::sin(u * 17 + s);
                f.box({u, -1.05f, .25f}, {.6f, .6f, .05f}, concrete, .006f, jitter);
            }
        }
        // Safety anchors for rope descent.
        for (int i = 0; i < 4; i++)
            for (float t : {-1.f, 1.f}) {
                auto p = a.as(access).offset((i - 1.5f) * x * .52f, t * (y - 1.65f), .2f);
                p.cone(0, .16f, .16f, .02f, zinc, 16);
                p.cone(.02f, .05f, .05f, .34f, zinc, 12);
                p.local(at(0, 0, .42f) * Mat4::rotation_x(kHalfPi)).rim(-.012f, .075f, .024f, .024f, yellow, 16);
            }
        screen();
        equipment(a.as(plant).offset(0, 0, .22f));
        davits(a.as(access).offset(0, 0, .22f));
    }

    float sx = x - 2.7f, sy = y - 2.7f, tall = 3.35f;
    void screen() {
        Prototype p;
        p.name = "Louvred screen bay";
        Frame a{p.meshes.emplace_back(), crown};
        for (int i = 0; i < 20; i++)
            a.offset(0, 0, .42f + i * .147f).local(Mat4::rotation_x(-.62f)).box({}, {1.395f, .19f, .014f}, alum);
        a.box({-.7f, -.02f, tall / 2}, {.055f, .15f, tall}, graphite, .004f);
        a.box({0, 0, tall}, {1.4f, .2f, .06f}, alum, .006f);
        a.box({0, 0, .28f}, {1.4f, .12f, .08f}, graphite, .004f);
        a.rod({-.7f, -.1f, 2.7f}, {-.7f, -1.5f, .05f}, .035f, zinc, 8);
        a.box({-.7f, -1.5f, .03f}, {.22f, .22f, .03f}, zinc);
        size_t bay = repeat(std::move(p));
        for (int s = 0; s < 4; s++) {
            float h = s % 2 ? sy : sx;
            int n = int(std::round(2 * h / module));
            for (int i = 0; i < n; i++) {
                // One leaf stands open on the service side.
                Mat4 xf = Mat4::rotation_z(-s * kHalfPi) *
                          at(((i + .5f) / n - .5f) * 2 * h, s % 2 ? sx : sy, deck + .2f);
                if (s == 2 && i == 2) xf = xf * at(-.7f, 0, 0) * Mat4::rotation_z(-1.25f) * at(.7f, 0, 0);
                float tone = Rng(seed.child("louvre", s).child(i)).range(.93f, 1.05f);
                place(bay, xf * Mat4::scale({2 * h / n / module, 1, 1}), tone);
            }
        }
        auto f = group("Screen corners", crown, at(0, 0, deck + .2f));
        for (float u : {-1.f, 1.f})
            for (float v : {-1.f, 1.f})
                f.box({u * sx, v * sy, tall / 2}, {.16f, .16f, tall + .06f}, graphite, .008f);
    }

    void equipment(Frame a) {
        // Two air-cooled screw chillers on spring isolators.
        for (int k = 0; k < 2; k++) {
            auto c = a.offset(-3.1f, 5.4f - k * 3.7f, 0);
            float l = 10.4f;
            for (float v : {-.95f, .95f})
                c.box({0, v, .16f}, {l, .14f, .22f}, zinc, .006f);
            for (int i = 0; i < 6; i++)
                for (float v : {-.95f, .95f})
                    c.box({(i - 2.5f) * 1.9f, v, .03f}, {.34f, .3f, .06f}, rubber);
            c.box({0, 0, .74f}, {l - .2f, 1.7f, .9f}, dark);
            for (int i = 0; i < 6; i++) {
                float u = (i - 2.5f) * l / 6;
                for (float s : {-1.f, 1.f}) {
                    // Microchannel coils splay into a V under each fan pair.
                    Vec2 coil[] = {{.62f, .5f}, {.68f, .5f}, {1.12f, 2.02f}, {1.05f, 2.02f}};
                    auto f = c.offset(u, 0, 0).local(Mat4::rotation_z(s < 0 ? kPi : 0));
                    f.extrude(coil, l / 6 - .1f, graphite);
                    for (int j = 1; j < 9; j++)
                        f.offset(0, .66f + .0484f * j, .5f + .168f * j).box({}, {l / 6 - .1f, .03f, .012f}, zinc);
                    f.box({l / 12, .92f, 1.25f}, {.07f, .5f, 1.55f}, enamel, .006f);
                    fan(c.offset(u, s * .57f, 2.12f), .5f, enamel, graphite);
                }
                c.box({u, 0, 2.07f}, {l / 6 - .008f, 2.36f, .11f}, enamel, .008f, .1f * std::sin(i * 4.f + k));
            }
            c.box({-l / 2 - .14f, 0, 1.02f}, {.34f, 1.7f, 1.5f}, enamel, .012f);
            for (float v : {-.42f, .42f})
                c.box({-l / 2 - .32f, v, 1.02f}, {.03f, .78f, 1.4f}, enamel, .008f, -.12f);
            c.offset(.4f, -.2f, .72f).local(Mat4::rotation_y(kHalfPi)).cone(-1.9f, .33f, .33f, 3.8f, rubber, 24);
            for (float v : {-.35f, .35f}) {
                Vec3 run[] = {{l / 2 - .3f, v, .7f}, {l / 2 + .75f + v, v, .7f}, {l / 2 + .75f + v, v, .42f},
                              {l / 2 + .75f + v, -8.2f + 3.7f * k, .42f}};
                c.pipe(run, .14f, steel, .24f, 14);
                c.local(at(l / 2 + .25f, v, .7f) * Mat4::rotation_y(kHalfPi)).cone(0, .2f, .2f, .05f, zinc, 18);
            }
        }
        // Induced-draft cooling tower with two cells and a basin.
        auto t = a.offset(6.6f, -3.6f, 0);
        t.box({0, 0, .12f}, {6.f, 3.3f, .22f}, zinc, .01f);
        t.box({0, 0, 1.35f}, {5.7f, 2.96f, 2.1f}, enamel, .014f, -.15f);
        for (float s : {-1.f, 1.f}) {
            for (int j = 0; j < 9; j++)
                t.local(at(0, s * 1.5f, .5f + j * .17f) * Mat4::rotation_x(-s * .7f))
                    .box({}, {5.5f, .17f, .012f}, graphite);
            for (int i = -2; i <= 2; i++)
                t.box({i * 1.4f, s * 1.56f, 1.3f}, {.06f, .05f, 2.f}, zinc);
            auto c = t.offset(s * 1.42f, 0, 2.4f);
            c.cone(0, 1.3f, 1.16f, .34f, enamel, 40);
            fan(c.offset(0, 0, .22f), 1.13f, zinc, graphite);
        }
        // Elevator overrun and stair bulkhead.
        auto e = a.offset(-3.8f, -4.4f, 0);
        e.box({0, 0, 1.45f}, {8.2f, 4.4f, 2.9f}, enamel, .02f, -.25f);
        for (int i = -10; i <= 10; i++)
            for (float s : {-1.f, 1.f})
                e.box({i * .39f, s * 2.21f, 1.42f}, {.05f, .03f, 2.76f}, enamel, 0, -.3f);
        e.box({0, 0, 2.94f}, {8.5f, 4.7f, .12f}, alum, .012f);
        e.box({0, 0, 3.005f}, {8.26f, 4.46f, .02f}, ply, 0, -.15f);
        e.box({2.6f, 2.24f, 1.08f}, {1.f, .06f, 2.14f}, graphite, .01f);
        e.box({-1.2f, 2.24f, 1.7f}, {2.2f, .05f, 1.2f}, dark);
        for (int i = 0; i < 9; i++)
            e.local(at(-1.2f, 2.27f, 1.17f + i * .13f) * Mat4::rotation_x(-.6f)).box({}, {2.2f, .12f, .01f}, alum);
        fan(e.offset(-2.6f, -.6f, 3.02f), .55f, zinc, graphite);
        e.offset(2.1f, -.8f, 3.f).cone(0, .28f, .28f, .85f, zinc, 20);
        e.offset(2.1f, -.8f, 3.8f).cone(0, .42f, .2f, .22f, zinc, 20);
        for (float u : {-3.f, -1.1f, .8f, 2.7f})
            e.box({u, 0, 3.02f}, {.07f, 4.46f, .012f}, ply, 0, -.7f);
        e.box({.5f, 1.2f, 3.12f}, {1.1f, 1.f, .22f}, zinc, .012f);
        e.box({.5f, 1.2f, 3.26f}, {1.2f, 1.1f, .06f}, alum, .02f);
        e.rod({3.7f, 1.8f, 2.9f}, {3.7f, 1.8f, 5.3f}, .025f, zinc, 8);
        for (float z : {4.3f, 4.7f, 5.1f})
            e.rod({3.35f, 1.8f, z}, {4.05f, 1.8f, z}, .01f, zinc, 6);
        for (float v : {-6.95f, 7.35f})
            a.pipe({{-10.6f, v, .14f}, {4.2f, v, .14f}, {4.2f, v - .5f, .14f}}, .035f, zinc, .12f);
        for (float u = -10; u < 4; u += 1.7f)
            for (float v : {-6.95f, 7.35f})
                a.box({u, v, .05f}, {.14f, .3f, .1f}, rubber);
        // Boiler flues rise just clear of the screen.
        for (int i = 0; i < 3; i++) {
            auto f = a.offset(2.1f + i * .85f, -6.6f, 0);
            f.box({0, 0, .1f}, {.7f, .7f, .2f}, zinc);
            f.cone(.2f, .23f, .23f, 3.5f, steel, 24);
            for (float z : {1.1f, 2.2f, 3.3f})
                f.cone(z, .25f, .25f, .05f, zinc, 24);
            f.cone(3.64f, .19f, .19f, .08f, dark, 24);
        }
        auto g = a.offset(9.2f, 5.f, 0);
        g.box({0, 0, .3f}, {2.4f, 4.6f, .22f}, graphite, .01f);
        g.box({0, 0, 1.35f}, {2.1f, 4.3f, 1.9f}, enamel, .04f, .1f);
        for (int i = -3; i <= 3; i++)
            g.box({1.065f, i * .5f, 1.35f}, {.02f, .4f, 1.4f}, graphite);
        g.box({0, -1.2f, 2.33f}, {1.5f, 1.3f, .04f}, dark);
        for (int i = -5; i <= 5; i++)
            g.box({0, -1.2f + i * .115f, 2.36f}, {1.5f, .02f, .05f}, alum);
        g.pipe({{.5f, 1.3f, 2.2f}, {.5f, 1.3f, 2.9f}, {.5f, 2.5f, 2.9f}}, .11f, rust, .2f);
        for (int i = 0; i < 5; i++) {
            float u = -9.2f + i * 1.3f;
            a.offset(u, -.9f, 0).cone(0, .07f, .06f, .55f, zinc, 12);
        }
    }

    // Two parapet davits carry the suspended stage two bays down the front.
    void davits(Frame a) {
        float reach = 1.25f, u0 = x * .52f, l = 5.6f;
        float drop = 2.55f * storey;
        for (float s : {-1.f, 1.f}) {
            auto d = a.offset(u0 + s * l * .42f, y - 1.f, 0);
            d.box({0, 0, .05f}, {.6f, .6f, .1f}, zinc, .008f);
            d.cone(.1f, .13f, .13f, .5f, zinc, 20);
            d.pipe({{0, 0, .5f}, {0, 0, 2.75f}, {0, reach + 1.1f, 2.95f}}, .085f, yellow, .4f, 14);
            d.rod({0, .02f, 1.5f}, {0, .95f, 2.72f}, .04f, yellow);
            d.box({0, reach + 1.05f, 2.8f}, {.12f, .3f, .24f}, graphite, .01f);
            d.box({.02f, -.16f, 1.05f}, {.3f, .26f, .4f}, graphite, .02f);
            for (float e : {-.06f, .06f})
                d.rod({e, reach + 1.05f, 2.75f}, {e, reach + 1.05f, -drop + 1.3f}, .008f, steel, 5);
        }
        auto p = a.offset(u0, y + reach + .05f, -drop);
        p.box({0, 0, 0}, {l, .7f, .05f}, alum, .006f);
        for (float v : {-.34f, .34f}) {
            for (float z : {.14f, .55f, 1.f})
                p.rod({-l / 2, v, z}, {l / 2, v, z}, .02f, alum, 8);
            for (int i = 0; i <= 6; i++)
                p.rod({(i / 6.f - .5f) * l, v, 0}, {(i / 6.f - .5f) * l, v, 1}, .018f, alum, 8);
            p.box({0, v, .1f}, {l, .012f, .16f}, yellow);
        }
        for (float s : {-1.f, 1.f}) {
            p.box({s * l * .42f, 0, .62f}, {.34f, .5f, .5f}, graphite, .03f);
            p.pipe({{s * l * .42f, -.34f, 0}, {s * l * .42f, -.34f, 1.35f}, {s * l * .42f, .34f, 1.35f},
                    {s * l * .42f, .34f, 0}}, .028f, yellow, .08f);
            p.local(at(s * l * .3f, -.42f, .5f) * Mat4::rotation_y(kHalfPi)).cone(-.14f, .1f, .1f, .28f, rubber, 14);
        }
        p.cone(.03f, .15f, .17f, .34f, yellow, 18);
    }

    void site() {
        CutoutVolume pad;
        pad.center = {0, 1.2f, 0};
        pad.half_extents = {x + 3.6f, y + 4.8f, 1};
        pad.blend_width = 4;
        pad.surface_material = concrete;
        asset.cutouts.push_back(pad);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 85;
        hint.slope_deg = .4f;
        hint.relief_amplitude = .12f;
        hint.ground_material = mat_id(B::AsphaltWeathered);
        hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.preferred_target_z = .5f * deck;
        hint.preferred_camera_dist = 60;

        float x0 = -x - 3.4f, x1 = x + 3.4f, y0 = -y - 3.f, y1 = y + 6.f;
        auto a = group("Plaza bed, curbs and furniture", plaza);
        a.box({0, (y0 + y1) / 2, -.2f}, {x1 - x0, y1 - y0, .46f}, concrete);
        for (int s = 0; s < 4; s++) {
            bool e = s % 2;
            float len = e ? y1 - y0 : x1 - x0;
            Vec3 c{e ? (s == 1 ? x1 : x0) : 0, e ? (y0 + y1) / 2 : (s ? y0 : y1), 0};
            int n = int(len / 1.8f);
            for (int i = 0; i < n; i++) {
                float t = ((i + .5f) / n - .5f) * len;
                Vec3 p = c + (e ? Y : X) * t - Z * .06f;
                float tone = Rng(seed.child("curb", s).child(i)).range(-.25f, .25f);
                a.box(p, e ? Vec3{.2f, len / n - .01f, .34f} : Vec3{len / n - .01f, .2f, .34f}, stone, .015f, tone);
            }
        }
        Prototype p;
        p.name = "Granite paver";
        Frame s{p.meshes.emplace_back(), plaza};
        s.box({0, 0, .03f}, {1.192f, .592f, .06f}, stone, .004f);
        size_t paver = repeat(std::move(p));
        int nx = int((x1 - x0 - .2f) / 1.2f), ny = int((y1 - y0 - .2f) / .6f);
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                float u = x0 + .1f + (i + .5f) * (x1 - x0 - .2f) / nx;
                float v = y0 + .1f + (j + .5f) * (y1 - y0 - .2f) / ny;
                if (std::abs(u) < x - .7f && std::abs(v) < y - .4f) continue;
                Rng r(seed.child("paver", j).child(i));
                bool band = i % 6 == 0;
                float tone = (band ? .5f : 1) * r.range(.84f, 1.14f) *
                             (1 + .2f * gradient_noise(phase + Vec3{u, v, 0} * .3f));
                float lift = r.range(-.002f, .002f);
                place(paver, at(u, v, .03f + lift) * Mat4::scale({(x1 - x0 - .2f) / nx / 1.2f,
                                                                (y1 - y0 - .2f) / ny / .6f, 1}), tone);
            }
        for (int i = -5; i <= 5; i++) {
            auto b = a.offset(i * 2.6f, y1 - .75f, .09f);
            b.cone(0, .09f, .09f, .95f, steel, 20);
            b.cone(.95f, .09f, .07f, .025f, steel, 20);
            b.cone(0, .13f, .13f, .02f, graphite, 20);
        }

        std::vector<size_t> tufts;
        for (int i = 0; i < 4; i++) {
            Prototype g;
            g.name = "Planter grass";
            g.curves.resize(2);
            g.curves[0].material = mat_id(B::LiveGrass);
            g.curves[1].material = mat_id(B::DryGrass);
            g.curves[0].part = g.curves[1].part = verge;
            float autumn = saturate(1 - 2.6f * std::abs(env.season - .4f));
            for (int j = 0; j < 170; j++) {
                Rng r(seed.child("tuft", i).child(j));
                Vec2 q = r.disk();
                float h = r.range(.35f, .85f), t = r.range(.002f, .005f), tint = r.range(-.8f, .8f);
                Vec3 root{.1f * q.x, .1f * q.y, -.02f}, bow{.42f * q.x, .42f * q.y, 0};
                g.curves[!r.chance(.25f + .6f * autumn)].add_strand(
                    {root, root + Z * (.55f * h) + bow * .15f, root + Z * (.9f * h) + bow * .5f,
                     root + Z * (h * (1 - .35f * length(q))) + bow},
                    {t, t, .7f * t, .0002f}, tint);
            }
            tufts.push_back(repeat(std::move(g)));
        }
        for (float side : {-1.f, 1.f}) {
            auto b = a.offset(side * (x - 3.2f), y1 - 2.5f, .09f);
            b.box({0, 0, .24f}, {7.2f, 1.5f, .5f}, basalt, .02f);
            b.box({0, 0, .47f}, {6.9f, 1.2f, .06f}, mat_id(B::DampSoil));
            b.box({0, -.98f, .4f}, {5.2f, .44f, .07f}, walnut, .01f);
            for (float u : {-2.f, 0.f, 2.f})
                b.box({u, -.98f, .18f}, {.08f, .36f, .36f}, graphite);
            for (int i = 0; i < 90; i++) {
                Rng r(seed.child("bed", side > 0).child(i));
                float u = r.range(-3.3f, 3.3f), v = r.range(-.5f, .5f), k = r.range(.6f, 1.15f);
                float yaw = r.uniform() * kTwoPi;
                place(tufts[r.range_int(0, 3)],
                      b.xf * at(u, v, .5f) * Mat4::rotation_z(yaw) * Mat4::scale(k * (1 - .8f * env.burn_severity)));
            }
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
        asset.meshes.reserve(32);
        unitized();
        skin();
        interior();
        ground();
        roof();
        site();
        seal([&](Vec3 p) {
            return p.z > .3f && p.z < deck && std::abs(p.x) < x - .2f && std::abs(p.y) < y - .2f;
        });
        double shell = 4. * x * y * (floors + 2);
        asset.estimated_mass_kg = shell * 780;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "glass_curtain_office_tower";
    asset.category = "building.commercial";
    Tower{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("glass_curtain_office_tower", "building.commercial",
                    "Twelve-storey unitized curtain wall office tower with recessed lobby and screened roof plant",
                    generate)
