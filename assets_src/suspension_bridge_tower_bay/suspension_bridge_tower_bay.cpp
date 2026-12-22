#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float ends[] = {-1, 1};

Mat4 at(Vec3 p) { return Mat4::translation(p); }
Mat4 yaw(float a) { return Mat4::rotation_z(a); }

// Local X runs along `dir`, local Z leans towards `up`.
Mat4 along(Vec3 p, Vec3 dir, Vec3 up = Z) {
    dir = normalize(dir);
    if (std::abs(dot(dir, up)) > .999f) up = X;
    Vec3 side = normalize(cross(up, dir));
    return Mat4::from_basis(dir, side, cross(dir, side), p);
}

// Grid over the unit square. The outward normal follows dU x dV.
template <class F> Mesh patch(int nx, int ny, MaterialId mat, PartId part, F point) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            float u = float(i) / nx, v = float(j) / ny;
            m.positions.push_back(point(u, v));
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    return m;
}

struct Kit {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    Vec3 drift = Rng(seed.child("drift")).unit_sphere() * 27;
    std::vector<float> datum{}; // Height of each prototype above its local grade.

    MaterialId finish(B from, const char* name, Vec3 rgb, float nir, float rough, Vec3 stain) {
        PhysicalMaterial m = out.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.weathering_tint = stain;
        return out.custom_materials.register_material(m);
    }
    template <class F> MaterialId adjust(MaterialId id, F change) {
        PhysicalMaterial m = out.custom_materials.get(id);
        change(m);
        return out.custom_materials.set_material(m);
    }
    // Brushed or sprayed film over mill steel. Rust bleeds through as the coating ages.
    MaterialId coating(const char* name, Vec3 rgb, float nir, float rough = .5f, Vec3 stain = {.15f, .066f, .032f}) {
        return adjust(finish(B::StandingSeamSteel, name, rgb, nir, rough, stain), [](PhysicalMaterial& m) {
            m.mat_class = MaterialClass::OpaqueDielectric;
            m.metallic = m.anisotropy = 0;
            m.bump_scale = 34;
            m.bump_strength = .035f;
            m.coat_weight = .08f;
            m.thermal_emissivity = .9f;
        });
    }
    // Colour comes from the vertices, so only the fine sand texture is procedural.
    MaterialId cement(const char* name) {
        return adjust(finish(B::LimeMortar, name, {.235f, .22f, .188f}, .26f, .85f, {.11f, .1f, .08f}), [](PhysicalMaterial& m) {
            m.bump_scale = 46;
            m.bump_strength = .12f;
            m.density_kg_m3 = 2350;
            m.moisture_darkening = .4f;
        });
    }

    // Storage is reserved up front so that layers may be held across calls.
    Mesh& layer(const char* name) {
        Mesh& m = out.meshes.emplace_back();
        m.name = name;
        return m;
    }

    static void box(Mesh& m, const Mat4& f, Vec3 size, MaterialId mat, PartId part, float bevel = .004f, float tint = 0) {
        geom_ops::append_mesh(m, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), f, tint);
    }
    // Rectangular stock between two points, `wide` across and `deep` towards `up`.
    static void bar(Mesh& m, Vec3 a, Vec3 b, float wide, float deep, MaterialId mat, PartId part, float tint = 0, Vec3 up = Z,
                    float bevel = .003f) {
        box(m, along((a + b) * .5f, b - a, up), {length(b - a), wide, deep}, mat, part, bevel, tint);
    }
    // Long plate divided along X so that vertex colour can vary over it.
    static void plate(Mesh& m, const Mat4& f, Vec3 size, MaterialId mat, PartId part, float tint = 0, float step = .4f) {
        Vec3 h = size * .5f;
        int n = std::max(1, int(size.x / step));
        for (float s : ends) {
            geom_ops::append_mesh(m, patch(n, 1, mat, part, [&](float u, float v) { return Vec3{(2 * u - 1) * h.x, (1 - 2 * v) * h.y * s, -s * h.z}; }), f, tint);
            geom_ops::append_mesh(m, patch(n, 1, mat, part, [&](float u, float v) { return Vec3{(2 * u - 1) * h.x, s * h.y, (1 - 2 * v) * h.z * s}; }), f, tint);
            geom_ops::append_mesh(m, patch(1, 1, mat, part, [&](float u, float v) { return Vec3{s * h.x, (2 * u - 1) * h.y * s, (2 * v - 1) * h.z}; }), f, tint);
        }
    }
    static void rod(Mesh& m, Vec3 a, Vec3 b, float r, MaterialId mat, PartId part, int sides = 10, float tint = 0) {
        auto f = Basis::from_normal(b - a);
        geom_ops::append_mesh(m, geom_ops::make_cylinder(r, r, length(b - a), sides, 1, mat, part),
                              Mat4::from_basis(f.tangent, f.bitangent, f.normal, a), tint);
    }
    // Rolled or plate-girder I section.
    static void girder(Mesh& m, Vec3 a, Vec3 b, float wide, float deep, float web, float flange, MaterialId mat, PartId part,
                       float tint = 0, Vec3 up = Z) {
        Mat4 f = along((a + b) * .5f, b - a, up);
        float l = length(b - a);
        box(m, f, {l, web, deep - 2 * flange}, mat, part, 0, tint);
        for (float s : ends) box(m, f * at(Z * (s * .5f * (deep - flange))), {l, wide, flange}, mat, part, .003f, tint);
    }

    uint32_t stock(Prototype p, float above = 2) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = id;
        datum.push_back(above);
        return id;
    }
    uint32_t stock(const char* name, Mesh m, float above = 2) {
        Prototype p;
        p.name = name;
        p.meshes.push_back(std::move(m));
        return stock(std::move(p), above);
    }
    void place(uint32_t id, const Mat4& xf, Vec3 tint = Vec3(1), float moisture = 0, MaterialId mat = 0) {
        InstanceState s;
        s.tint_scale = tint;
        s.moisture = moisture;
        s.material_override = mat;
        out.instances[id].add(xf, s);
    }

    // Weathered cast concrete. Runoff starts at elevation `top`, splash and algae rise from `damp`.
    Vec4 cast(Vec3 p, Vec3 n, float top, float damp, Vec3 base = {.25f, .234f, .198f}) const {
        Vec3 q = p + drift;
        float s = p.x * std::abs(n.y) + p.y * std::abs(n.x), fall = std::max(0.f, top - p.z), wall = 1 - std::abs(n.z);
        float blotch = fbm(q * .6f, 4), fine = gradient_noise(q * 7.3f);
        float lift = hash_float(uint32_t(int(std::floor(fall / 1.22f)) * 31 + int(std::floor(s / 2.44f + 50)) * 7 + 11)) - .5f;
        float joint = std::min(std::abs(fall - 1.22f * std::round(fall / 1.22f)), std::abs(s - 2.44f * std::round(s / 2.44f)));
        float seam = wall * (1 - smoothstep(.01f, .05f, joint));
        float vein = fbm(Vec3{s * 1.9f, fall * .1f, drift.x}, 4) + .4f * gradient_noise({s * 9, fall * .3f, drift.y});
        float streak = wall * smoothstep(.0f, .42f, vein) * std::exp(-.45f * fall) * (.3f + wear);
        float lime = wall * smoothstep(.36f, .55f, gradient_noise({s * 3.1f, fall * .24f, drift.z})) * wear;
        float wick = 1 - smoothstep(-.05f, .85f, p.z - damp + .7f * blotch);
        Vec3 c = base * (1 + .55f * blotch + .14f * fine + .16f * lift * wall - .18f * seam - .12f * (1 - wall) * wear);
        c = lerp(c, Vec3{.062f, .058f, .049f}, saturate(.82f * streak));
        c = lerp(c, Vec3{.33f, .315f, .28f}, .35f * lime);
        c = lerp(c, Vec3{.052f, .056f, .034f}, .78f * wick);
        return {vmax(c, Vec3(.02f)), 1.08f * luminance(c) + .05f * wick};
    }
    // Hexahedron with corners ordered by x, y and z bits, eased arrises and poured faces.
    void pour(Mesh& m, const std::array<Vec3, 8>& c, float cell, float top, float damp, MaterialId mat, PartId part,
              float ease = .022f, Vec3 base = {.25f, .234f, .198f}) const {
        Vec3 middle;
        for (auto v : c) middle += v / 8;
        auto add = [&](Vec3 a, Vec3 b, Vec3 d, Vec3 e, Vec3 outward, int nx, int ny) {
            if (dot(cross(b - a, e - a), outward) < 0) std::swap(b, e), std::swap(nx, ny);
            Mesh f = patch(nx, ny, mat, part, [&](float u, float v) { return lerp(lerp(a, b, u), lerp(e, d, u), v); });
            for (size_t i = 0; i < f.positions.size(); ++i) f.vertex_albedo.push_back(cast(f.positions[i], f.normals[i], top, damp, base));
            geom_ops::append_mesh(m, f);
        };
        // Face index = 2 * axis + side. Each corner is pulled in along its two face edges.
        auto inset = [&](int axis, int corner) {
            Vec3 p = c[corner];
            for (int k = 1; k < 3; ++k) p += normalize(c[corner ^ (1 << ((axis + k) % 3))] - c[corner]) * ease;
            return p;
        };
        for (int axis = 0; axis < 3; ++axis) {
            int j = 1 << ((axis + 1) % 3), k = 1 << ((axis + 2) % 3);
            for (int side : {0, 1}) {
                int o = side << axis;
                Vec3 a = inset(axis, o), b = inset(axis, o + j), d = inset(axis, o + j + k), e = inset(axis, o + k);
                add(a, b, d, e, (a + b + d + e) * .25f - middle, std::max(1, int(length(b - a) / cell)), std::max(1, int(length(e - a) / cell)));
                // The arris shared with the next axis.
                for (int other : {0, 1}) {
                    int p = o + (other ? j : 0), q = p + k, next = (axis + 1) % 3;
                    Vec3 u = inset(axis, p), v = inset(axis, q), w = inset(next, q), t = inset(next, p);
                    add(u, v, w, t, (u + v + w + t) * .25f - middle, std::max(1, int(length(v - u) / cell)), 1);
                }
            }
        }
    }
    // Axis-aligned block given by its lower and upper corners.
    static std::array<Vec3, 8> brick(Vec3 lo, Vec3 hi) {
        std::array<Vec3, 8> c;
        for (int i = 0; i < 8; ++i) c[i] = {i & 1 ? hi.x : lo.x, i & 2 ? hi.y : lo.y, i & 4 ? hi.z : lo.z};
        return c;
    }

    // Bake occlusion, then express heights above the local grade instead of the asset datum.
    void complete(float grade) {
        geom_ops::populate_surface_attrs(out);
        for (auto& m : out.meshes)
            for (auto& a : m.attrs) a.height_above_ground = std::max(0.f, a.height_above_ground - grade);
        for (size_t i = 0; i < datum.size(); ++i)
            for (auto& m : out.prototypes[i].meshes)
                for (auto& a : m.attrs) {
                    a.height_above_ground = datum[i];
                    a.sky_exposure = std::max(a.sky_exposure, .5f);
                    a.drip_factor *= .5f;
                }
        std::erase_if(out.instances, [](auto& g) { return g.transforms.empty(); });
        std::erase_if(out.meshes, [](auto& m) { return m.empty(); });
        auto trim = [](auto&... v) { (v.shrink_to_fit(), ...); };
        for (auto& m : out.meshes)
            trim(m.positions, m.normals, m.tangents, m.uvs, m.attrs, m.indices, m.face_materials, m.face_parts, m.vertex_albedo);
        for (auto& g : out.instances) trim(g.transforms, g.states);
    }
};

struct Tower : Kit {
    float half;                                   // Half length of the deck bay
    bool continuous;                              // Carry deck and cables on through the neighbouring bays
    static constexpr float plane = 5.75f;         // Cable, truss and leg centreline
    static constexpr float deck = 11.2f, low = 7.6f, high = 10.55f;
    static constexpr float base = 3.7f, saddle = 37.1f, lane = 3.42f;
    static constexpr int panels = 8;
    float bay = 2 * half / panels;

    PartId asphalt = out.register_part("Asphalt wearing course", "road.surface");
    PartId leg = out.register_part("Cellular steel tower legs", "bridge.tower");
    PartId strut = out.register_part("Portal struts and cross bracing", "bridge.tower");
    PartId caisson = out.register_part("Concrete pier caisson", "bridge.pier");
    PartId rivets = out.register_part("Rivets and anchor bolts", "hardware.fastener");
    PartId cast_ = out.register_part("Cable saddles and bands", "bridge.saddle");
    PartId cable = out.register_part("Wrapped main cables", "bridge.main_cable");
    PartId hanger = out.register_part("Suspender ropes", "bridge.suspender");
    PartId truss = out.register_part("Stiffening truss", "bridge.truss");
    PartId floor = out.register_part("Floor beams and deck slab", "bridge.deck");
    PartId walk = out.register_part("Pedestrian catwalk", "bridge.walkway");
    PartId rail = out.register_part("Railings and barriers", "bridge.railing");
    PartId marking = out.register_part("Lane markings", "road.marking");
    PartId lamp = out.register_part("Lamp standards and beacons", "utility.streetlight");
    PartId fender = out.register_part("Timber fendering", "bridge.fender");
    PartId sea = out.register_part("Harbor water", "water.marine");

    static constexpr Vec3 oxide{.19f, .029f, .0135f};
    MaterialId red = coating("oxide_red_paint", oxide, .3f, .5f, {.105f, .042f, .024f});
    MaterialId concrete = cement("pier_concrete");
    MaterialId bitumen = finish(B::AsphaltWeathered, "bridge_asphalt", {.036f, .0355f, .0345f}, .06f, .87f, {.1f, .092f, .078f});
    MaterialId yellow = finish(B::DefaultNeutral, "edge_paint", {.47f, .28f, .028f}, .52f, .6f, {.12f, .1f, .07f});
    MaterialId white = finish(B::DefaultNeutral, "road_paint", {.52f, .51f, .47f}, .55f, .6f, {.14f, .13f, .11f});
    MaterialId zinc = finish(B::GalvanizedSteel, "weathered_zinc", {.3f, .31f, .315f}, .24f, .5f, {.17f, .12f, .08f});
    MaterialId wire = coating("wrapped_cable_paint", {.175f, .029f, .0145f}, .27f, .55f, {.09f, .042f, .027f});
    MaterialId timber = finish(B::WeatheredTimber, "tarred_fender", {.062f, .048f, .036f}, .12f, .82f, {.05f, .046f, .034f});
    MaterialId glass = finish(B::DefaultNeutral, "lamp_globe", {.55f, .53f, .46f}, .5f, .2f, {.2f, .18f, .15f});
    MaterialId ruby = finish(B::DefaultNeutral, "beacon_lens", {.36f, .012f, .012f}, .4f, .18f, {.15f, .03f, .02f});
    uint32_t rivet = 0, anchor = 0;

    float sag(float x) const { return 14 + (saddle - 14) * std::pow(1 - std::abs(x) / 104, 2.f); }
    float tone(const char* tag, int i, float amount) const { return amount * (2 * Rng(seed.child(tag, i)).uniform() - 1); }

    // Salt air chalks the sunlit paint, soot gathers under ledges and rust weeps from the seams.
    void weather(Mesh& m, float seams = 0) const {
        for (size_t i = m.vertex_albedo.size(); i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], q = p + drift, n = m.normals[i];
            float s = p.x * std::abs(n.y) + p.y * std::abs(n.x);
            float blotch = fbm(q * .5f, 4), weep = fbm(Vec3{s * 2.6f, p.z * .16f, drift.x}, 4) + .3f * gradient_noise({s * 11, p.z * .5f, 2});
            float under = seams > 0 ? std::exp(-1.6f * std::abs(std::remainder(p.z - base, seams) + .5f * seams)) : .4f;
            float rust = smoothstep(.3f, .75f, weep * 1.35f + .28f * under + .3f * (wear - .6f)) * (.4f + .6f * wear);
            Vec3 c = oxide * (1 + .42f * blotch);
            c = lerp(c, Vec3{.27f, .066f, .037f}, .4f * wear * saturate(.35f + blotch + .3f * n.z)); // Chalking
            c = lerp(c, Vec3{.075f, .035f, .023f}, .75f * rust);
            c = lerp(c, Vec3{.05f, .03f, .024f}, .35f * std::max(0.f, -n.z));
            m.vertex_albedo.push_back({vmax(c, Vec3(.012f)), lerpf(.3f, .15f, rust)});
        }
    }

    void stud(Vec3 p, Vec3 n) {
        auto f = Basis::from_normal(n);
        uint32_t k = uint32_t(int(p.x * 97) * 131 + int(p.z * 113) + int(p.y * 61));
        place(rivet, Mat4::from_basis(f.tangent, f.bitangent, f.normal, p), Vec3(.75f + .4f * hash_float(k)));
    }

    // Setback tier with a notched plan. Vertical faces are split so colour can run down them.
    void tier(Mesh& m, Vec2 c, Vec2 h, float notch, float z0, float z1, PartId part, bool fluted) const {
        std::vector<Vec2> quarter{{h.x, h.y - 2 * notch}, {h.x - notch, h.y - 2 * notch}, {h.x - notch, h.y - notch}, {h.x - 2 * notch, h.y - notch}, {h.x - 2 * notch, h.y}};
        std::vector<Vec2> plan;
        for (int q = 0; q < 4; ++q)
            for (size_t k = 0; k < quarter.size(); ++k) {
                Vec2 p = quarter[q % 2 ? quarter.size() - 1 - k : k];
                plan.push_back({q == 0 || q == 3 ? p.x : -p.x, q < 2 ? p.y : -p.y});
            }
        int n = plan.size(), rows = std::max(1, int((z1 - z0) / .45f));
        for (int k = 0; k < n; ++k) {
            Vec2 a = plan[k], b = plan[(k + 1) % n];
            float wide = length(b - a);
            Vec2 in = Vec2{-(b - a).y, (b - a).x} / wide;
            bool flute = fluted && wide > 2.5f * notch && z1 - z0 > 2;
            // Recessed panel in the middle of each broad face.
            geom_ops::append_mesh(m, patch(flute ? 12 : std::max(1, int(wide / .4f)), rows, red, part, [&](float u, float v) {
                float z = lerpf(z0, z1, v), t = u;
                if (flute) {
                    constexpr float stops[] = {0, .18f, .2f, .32f, .34f, .44f, .46f, .54f, .56f, .66f, .68f, .8f, 1};
                    t = stops[int(std::lround(u * 12))];
                }
                Vec2 p = a + (b - a) * t;
                bool sunk = flute && ((t > .19f && t < .33f) || (t > .45f && t < .55f) || (t > .67f && t < .79f));
                if (sunk && v > .001f && v < .999f) p += in * .07f;
                return Vec3{c.x + p.x, c.y + p.y, z};
            }));
        }
        for (int top : {0, 1}) {
            Mesh cap;
            cap.default_material = red;
            cap.default_part = part;
            cap.positions.push_back({c.x, c.y, top ? z1 : z0});
            for (auto p : plan) cap.positions.push_back({c.x + p.x, c.y + p.y, top ? z1 : z0});
            for (int k = 0; k < n; ++k) {
                uint32_t a = 1 + k, b = 1 + (k + 1) % n;
                if (!top) std::swap(a, b);
                cap.indices.insert(cap.indices.end(), {0, a, b});
            }
            geom_ops::compute_tangents(cap);
            geom_ops::ensure_attrs(cap);
            geom_ops::append_mesh(m, cap);
        }
    }

    struct Setback {
        float z, hx, hy;
    };
    static constexpr Setback steps[] = {{base, 1.45f, 1.08f}, {13.4f, 1.32f, .97f}, {21.6f, 1.18f, .86f}, {29.2f, 1.04f, .76f}, {35.6f, .9f, .66f}};

    void legs() {
        for (float s : ends) {
            Mesh& m = layer("Tower leg");
            Vec2 c{0, s * plane};
            tier(m, c, {1.85f, 1.42f}, .1f, base - .02f, base + .22f, leg, false);
            tier(m, c, {1.62f, 1.22f}, .12f, base + .2f, base + 1.1f, leg, false);
            for (int k = 0; k < 4; ++k) {
                auto a = steps[k], b = steps[k + 1];
                tier(m, c, {a.hx, a.hy}, .13f, a.z, b.z, leg, true);
                // Stepped collar below each setback.
                tier(m, c, {a.hx + .05f, a.hy + .05f}, .13f, b.z - .55f, b.z - .1f, leg, false);
                for (float z = a.z + 1.52f; z < b.z - .8f; z += 1.52f) {
                    // Butt straps cover the horizontal plate seams.
                    tier(m, c, {a.hx + .012f, a.hy + .012f}, .13f, z - .13f, z + .13f, leg, false);
                    for (float o : {-.075f, .075f})
                        for (float t : ends) {
                            for (int j = 0; j < 14; ++j) stud({c.x + (a.hx - .3f) * (j - 6.5f) / 6.5f, c.y + t * (a.hy + .012f), z + o}, Y * t);
                            for (int j = 0; j < 10; ++j) stud({c.x + t * (a.hx + .012f), c.y + (a.hy - .3f) * (j - 4.5f) / 4.5f, z + o}, X * t);
                        }
                }
            }
            auto t = steps[4];
            tier(m, c, {t.hx, t.hy}, .11f, t.z, saddle - .55f, leg, false);
            tier(m, c, {t.hx + .16f, t.hy + .1f}, .1f, t.z + .3f, t.z + .55f, leg, false);
            weather(m, 1.52f);
            for (int j = 0; j < 12; ++j)
                for (float o : ends) {
                    place(anchor, at({(j - 5.5f) * .31f, c.y + o * 1.32f, base + .22f}));
                    if (j < 8) place(anchor, at({o * 1.74f, c.y + (j - 3.5f) * .31f, base + .22f}));
                }
        }
    }

    void portals() {
        Mesh& m = layer("Portal struts");
        struct Portal {
            float z, deep, wide;
        };
        for (auto [z, deep, wide] : {Portal{17.9f, 2.3f, 1.5f}, {25.7f, 2.0f, 1.35f}, {33.6f, 2.3f, 1.2f}}) {
            float in = plane - .7f;
            for (float o : ends) {
                // Fluted face plates between flange boxes.
                for (int k = 0; k < 21; ++k) {
                    float y = lerpf(-in, in, (k + .5f) / 21), w = 2 * in / 21;
                    bool rib = k % 2 == 0;
                    geom_ops::append_mesh(m, patch(1, 6, red, strut, [&](float u, float v) {
                        return Vec3{o * (wide / 2 - (rib ? 0 : .09f)), y + (u - .5f) * w * o, z + (v - .5f) * deep};
                    }));
                    for (float t : ends)
                        if (!rib) geom_ops::append_mesh(m, patch(1, 6, red, strut, [&](float u, float v) {
                            return Vec3{o * (wide / 2 - .09f * (t * o > 0 ? u : 1 - u)), y + t * w / 2, z + (v - .5f) * deep};
                        }));
                }
            }
            for (float t : ends) {
                plate(m, at({0, 0, z + t * (deep / 2 + .06f)}) * yaw(kHalfPi), {2 * in, wide + .16f, .12f}, red, strut);
                plate(m, at({0, 0, z + t * (deep / 2 - .18f)}) * yaw(kHalfPi), {2 * in, wide + .07f, .1f}, red, strut);
            }
            // Corner brackets descend in steps against the inner faces of the legs.
            for (float s : ends)
                for (int k = 0; k < 4; ++k) {
                    float drop = .62f * (4 - k), run = .34f + .36f * k;
                    box(m, at({0, s * (in - .15f - run / 2), z - deep / 2 - drop / 2}), {wide - .12f - .05f * k, run, drop}, red, strut, .012f);
                }
            for (float o : ends)
                for (float t : ends)
                    for (int k = 0; k < 46; ++k) stud({o * (wide / 2 + .035f), lerpf(-in + 1.2f, in - 1.2f, k / 45.f), z + t * (deep / 2 - .18f)}, X * o);
        }
        // Crossed box struts between the caisson and the deck, with a transverse girder under the road.
        float in = plane - .95f;
        for (float o : ends) {
            Vec3 a{0, -o * in, base + .7f}, b{0, o * in, low - .75f};
            Mat4 f = along((a + b) * .5f + X * (o * .02f), b - a);
            plate(m, f, {length(b - a), .85f, .55f}, red, strut);
            for (float t : ends) plate(m, f * at({0, 0, t * .3f}), {length(b - a), 1.0f, .05f}, red, strut);
        }
        plate(m, at({0, 0, low - .45f}) * yaw(kHalfPi), {2 * in, 1.3f, .7f}, red, strut);
        for (float s : ends)
            for (float e : ends) {
                // Brackets carry the truss bearings on either side of the leg.
                box(m, at({e * 1.62f, s * plane, low - .42f}), {.5f, .7f, .5f}, red, strut, .015f);
                box(m, at({e * 1.62f, s * plane, low - .16f}), {.42f, .5f, .08f}, red, strut, .008f);
            }
        weather(m);
    }

    void saddles() {
        Mesh& m = layer("Cable saddles");
        for (float s : ends) {
            Vec2 c{0, s * plane};
            tier(m, c, {1.12f, .62f}, .08f, saddle - .56f, saddle - .34f, cast_, false);
            // Ribbed trough with a domed cover following the cable over the crown.
            for (int k = -4; k <= 4; ++k) {
                float x = .24f * k, h = .55f - .05f * k * k * .25f;
                box(m, at({x, c.y, saddle - .34f + h / 2}), {.07f, .98f, h}, red, cast_, .008f);
            }
            geom_ops::append_mesh(m, patch(24, 16, red, cast_, [&](float u, float v) {
                float x = 1.18f * (2 * u - 1), a = kPi * v, r = .46f;
                return Vec3{x, c.y - r * std::cos(a), sag(x) - .14f - .32f * x * x * .35f + r * 1.05f * std::sin(a)};
            }));
            box(m, at({0, c.y, saddle - .1f}), {2.1f, .82f, .5f}, red, cast_, .03f);
            // Stepped cap and obstruction light.
            tier(m, c, {.42f, .34f}, .05f, saddle + .3f, saddle + .56f, cast_, false);
            tier(m, c, {.28f, .24f}, .04f, saddle + .56f, saddle + .74f, cast_, false);
        }
        weather(m);
        Mesh& l = layer("Obstruction lights");
        for (float s : ends) {
            geom_ops::append_mesh(l, geom_ops::make_cylinder(.11f, .11f, .06f, 20, 1, zinc, lamp), at({0, s * plane, saddle + .74f}));
            geom_ops::append_mesh(l, geom_ops::make_cylinder(.085f, .07f, .17f, 20, 1, ruby, lamp), at({0, s * plane, saddle + .8f}));
            geom_ops::append_mesh(l, geom_ops::make_cylinder(.09f, .02f, .04f, 20, 1, zinc, lamp), at({0, s * plane, saddle + .97f}));
        }
    }

    // Main cable, bands, hand ropes and paired suspenders between two stations.
    void cables(float from, float to) {
        Mesh& m = layer("Main cable");
        CurveSet ropes;
        ropes.name = "Suspenders and hand ropes";
        ropes.type = CurveSet::CurveType::RoundBSpline;
        ropes.material = wire;
        ropes.part = hanger;
        constexpr float r = .27f;
        for (float s : ends) {
            int n = std::max(12, int((to - from) / .55f));
            geom_ops::append_mesh(m, patch(n, 22, wire, cable, [&](float u, float v) {
                float x = lerpf(from, to, u), a = v == 1 ? 0 : -v * kTwoPi, slope = (sag(x + .05f) - sag(x - .05f)) / .1f;
                Vec3 up = normalize(Vec3{-slope, 0, 1});
                return Vec3{x, s * plane, sag(x)} + (Y * std::cos(a) + up * std::sin(a)) * r;
            }));
            for (float t : ends) {
                std::vector<Vec3> p;
                std::vector<float> w;
                for (int k = 0; k <= 40; ++k) {
                    float x = lerpf(from, to, k / 40.f);
                    p.push_back({x, s * plane + t * .42f, sag(x) + 1.05f});
                    w.push_back(.011f);
                }
                ropes.add_strand(p, w);
            }
            int first = int(std::ceil((from + .1f) / bay)), last = int(std::floor((to - .1f) / bay));
            for (int k = first; k <= last; ++k) {
                float x = k * bay;
                if (std::abs(x) < 1.5f) continue;
                float slope = (sag(x + .05f) - sag(x - .05f)) / .1f, z = sag(x);
                Vec3 dir = normalize(Vec3{1, 0, slope});
                Mat4 f = along({x, s * plane, z}, dir);
                geom_ops::append_mesh(m, geom_ops::make_cylinder(r + .045f, r + .045f, .85f, 26, 1, red, cast_), f * Mat4::rotation_y(kHalfPi) * at(Z * -.425f));
                for (float t : ends) {
                    // Bolted flanges, hand-rope posts and the two rope legs of the hanger.
                    box(m, f * at({0, t * (r + .06f), 0}), {.8f, .1f, .16f}, red, cast_, .008f);
                    for (int b = 0; b < 4; ++b) rod(m, f.transform_point({-.3f + .2f * b, t * (r + .06f), -.12f}), f.transform_point({-.3f + .2f * b, t * (r + .06f), .12f}), .017f, red, cast_, 6);
                    rod(m, {x, s * plane + t * (r + .05f), z}, {x, s * plane + t * .42f, z + 1.07f}, .017f, red, cast_, 8);
                    for (float o : ends) {
                        Vec3 a{x + o * .12f, s * plane + t * .3f, z}, b{x + o * .12f, s * plane + t * .2f, high + .55f};
                        ropes.add_strand({a, lerp(a, b, .33f), lerp(a, b, .67f), b}, {.03f, .03f, .03f, .03f});
                        rod(m, b - Z * .55f, b + Z * .12f, .052f, red, cast_, 10);
                    }
                }
            }
        }
        weather(m);
        out.curves.push_back(std::move(ropes));
    }

    // One truss panel centred on the origin, instanced along the span.
    uint32_t bayPrototype() {
        Prototype p;
        p.name = "Stiffened deck panel";
        Mesh m;
        m.name = "Truss and floor steel";
        float h = bay / 2;
        for (float s : ends) {
            for (float z : {low, high}) {
                plate(m, at({0, s * plane, z}), {bay, .4f, .03f}, red, truss, 0, .5f);
                for (float t : ends) plate(m, at({0, s * plane + t * .17f, z - .17f}), {bay, .018f, .36f}, red, truss, 0, .5f);
                plate(m, at({0, s * plane, z - .35f}), {bay, .4f, .02f}, red, truss, 0, .5f);
                for (float e : ends) {
                    box(m, at({e * (h - .28f), s * (plane + .185f), z - .17f + (z == low ? .16f : -.16f)}), {.56f, .016f, .66f}, red, truss, .002f, .15f);
                    box(m, at({e * (h - .28f), s * (plane - .185f), z - .17f + (z == low ? .16f : -.16f)}), {.56f, .016f, .66f}, red, truss, .002f, .15f);
                }
            }
            girder(m, {-h + .001f, s * plane, low - .17f}, {-h + .001f, s * plane, high - .17f}, .22f, .3f, .014f, .02f, red, truss, .1f, X);
            girder(m, {0, s * plane, low - .17f}, {0, s * plane, high - .17f}, .2f, .2f, .012f, .016f, red, truss, -.1f, X);
            for (float e : ends) girder(m, {e * (h - .2f), s * plane, low + .05f}, {e * .12f, s * plane, high - .36f}, .26f, .26f, .014f, .02f, red, truss, .05f * e);
        }
        // Transverse floor beam with knees, stringers and bottom laterals.
        girder(m, {-h, -plane, high - .32f}, {-h, plane, high - .32f}, .36f, 1.0f, .016f, .026f, red, floor);
        girder(m, {-h, -plane, low - .17f}, {-h, plane, low - .17f}, .24f, .3f, .014f, .02f, red, floor);
        for (float s : ends) {
            bar(m, {-h, 0, low - .05f}, {-h, s * (plane - .3f), high - .8f}, .16f, .16f, red, floor);
            bar(m, {-h, -s * (plane - .2f), low - .36f - .02f * s}, {h, s * (plane - .2f), low - .36f - .02f * s}, .2f, .02f, red, floor);
        }
        for (int k = -2; k <= 2; ++k) girder(m, {-h, 1.55f * k, deck - .55f}, {h, 1.55f * k, deck - .55f}, .2f, .5f, .012f, .018f, red, floor);
        weather(m);
        p.meshes.push_back(std::move(m));

        Mesh slab;
        slab.name = "Deck slab and kerbs";
        pour(slab, brick({-h + .006f, -lane - .28f, deck - .3f}, {h - .006f, lane + .28f, deck - .08f}), .5f, deck, -20, concrete, floor, .012f, {.17f, .16f, .138f});
        for (float s : ends) pour(slab, brick({-h + .006f, std::min(s * lane, s * (lane + .3f)), deck - .12f}, {h - .006f, std::max(s * lane, s * (lane + .3f)), deck + .16f}), .3f, deck + .2f, -20, concrete, floor, .03f, {.2f, .19f, .165f});
        p.meshes.push_back(std::move(slab));

        Mesh r;
        r.name = "Barriers and catwalk";
        for (float s : ends) {
            // Two-rail traffic barrier on the kerb.
            for (float z : {.42f, .78f}) box(r, at({0, s * (lane + .1f), deck + z}), {bay, .1f, .13f}, zinc, rail, .012f);
            for (float x : {-.25f * bay, .25f * bay}) {
                box(r, at({x, s * (lane + .2f), deck + .5f}), {.12f, .09f, .72f}, zinc, rail, .006f);
                box(r, at({x, s * (lane + .2f), deck + .17f}), {.2f, .2f, .022f}, zinc, rail, .003f);
            }
        }
        // Grated footway on the +Y side, a narrow inspection walk on the other.
        for (float s : ends) {
            float y0 = lane + .34f, y1 = plane - 1.13f, z = deck + .06f;
            for (float y : {y0, .5f * (y0 + y1), y1}) box(r, at({0, s * y, z - .11f}), {bay, .06f, .14f}, zinc, walk, .003f);
            if (s > 0) for (int k = 0; k < 10; ++k) box(r, at({0, s * lerpf(y0, y1, (k + .5f) / 10), z - .018f}), {bay - .01f, (y1 - y0) / 10 - .012f, .036f}, zinc, walk, .003f, .2f * std::sin(k * 2.3f));
            else for (int k = 0; k < 26; ++k) box(r, at({-h + (k + .5f) * bay / 26, s * .5f * (y0 + y1), z - .018f}), {.012f, y1 - y0, .036f}, zinc, walk, 0);
            for (float x : {-h + .02f, -h / 2, 0.f, h / 2}) box(r, at({x, s * (y1 + .02f), z + .55f}), {.06f, .06f, 1.16f}, red, rail, .004f);
            box(r, at({0, s * (y1 + .02f), z + 1.14f}), {bay, .085f, .06f}, red, rail, .012f);
            box(r, at({0, s * (y1 + .02f), z + .13f}), {bay, .045f, .045f}, red, rail, .004f);
            for (int k = 0; k < 24; ++k) box(r, at({-h + (k + .5f) * bay / 24, s * (y1 + .02f), z + .63f}), {.018f, .018f, .98f}, red, rail, 0);
        }
        p.meshes.push_back(std::move(r));
        return stock(std::move(p), 9);
    }

    uint32_t lampPrototype() {
        Mesh m;
        auto turn = [&](float r0, float r1, float z, float h, MaterialId mat) { geom_ops::append_mesh(m, geom_ops::make_cylinder(r0, r1, h, 16, 1, mat, lamp), at(Z * z)); };
        turn(.13f, .11f, 0, .5f, red);
        turn(.075f, .055f, .5f, 4.6f, red);
        turn(.1f, .1f, 5.02f, .08f, red);
        rod(m, {0, 0, 5}, {0, 1.15f, 5.55f}, .035f, red, lamp);
        box(m, at({0, 1.3f, 5.6f}), {.3f, .62f, .12f}, red, lamp, .03f);
        box(m, at({0, 1.32f, 5.525f}), {.22f, .42f, .05f}, glass, lamp, .012f);
        return stock("Lamp standard", std::move(m), 12);
    }

    static float crown(float y) { return deck - .018f * std::abs(y); }
    void roadway(float from, float to) {
        Mesh& road = layer("Asphalt");
        Mesh m = patch(int((to - from) / .3f), 32, bitumen, asphalt, [&](float u, float v) {
            float x = lerpf(from, to, u), y = lerpf(-lane, lane, v), rut = std::abs(std::abs(std::abs(y) - 1.72f) - .85f);
            return Vec3{x, y, crown(y) - .006f * (1 - smoothstep(.1f, .45f, rut)) + .004f * fbm(Vec3{x * .7f, y, 0} + drift, 3)};
        });
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            m.uvs[i] = {p.y / lane, 1};
            m.attrs[i].color_jitter = clampf(1.1f * fbm(p * .5f + drift, 4), -1, 1);
            m.attrs[i].wear = .3f * smoothstep(2.9f, 3.4f, std::abs(p.y));
        }
        geom_ops::append_mesh(road, m);
        Mesh& paint = layer("Lane markings");
        auto stripe = [&](float y, float w, MaterialId mat) {
            geom_ops::append_mesh(paint, patch(int((to - from) / .6f), 1, mat, marking, [&](float u, float v) {
                float yy = y + (v - .5f) * w;
                return Vec3{lerpf(from, to, u), yy, crown(yy) + .0085f};
            }));
        };
        for (float s : ends) {
            stripe(s * .11f, .105f, yellow);
            stripe(s * 3.2f, .11f, white);
        }
    }
    void finger_joints() {
        Mesh& j = layer("Finger joints");
        for (float e : ends)
            for (int k = 0; k < 46; ++k) {
                float y = lerpf(-lane + .06f, lane - .06f, k / 45.f);
                box(j, at({e * 1.62f + (k % 2 ? .05f : -.05f), y, crown(y) + .002f}), {.26f, .085f, .02f}, zinc, floor, .002f);
            }
    }

    // Pier plan: straight flanks along the current with rounded cutwaters.
    static Vec2 outline(float u, float hx, float hy) {
        float straight = 2 * (hy - hx), arc = kPi * hx, s = u * (2 * straight + 2 * arc);
        if (s < straight) return {hx, s - straight / 2};
        s -= straight;
        if (s < arc) return {hx * std::cos(s / hx), straight / 2 + hx * std::sin(s / hx)};
        s -= arc;
        if (s < straight) return {-hx, straight / 2 - s};
        s -= straight;
        return {-hx * std::cos(s / hx), -straight / 2 - hx * std::sin(s / hx)};
    }
    void foundation() {
        Mesh& m = layer("Pier caisson");
        struct Ring {
            float z, hx, hy;
        };
        // The turbid water hides the shaft within a metre, so it stops there.
        // Battered shaft, projecting coping, weathered top and two leg pedestals.
        constexpr Ring rings[] = {{-.95f, 4.23f, 10.43f}, {2.35f, 4.12f, 10.32f}, {2.4f, 4.34f, 10.54f}, {2.95f, 4.34f, 10.54f}, {3.02f, 4.27f, 10.47f}, {3.12f, 3.0f, 9.2f}};
        for (size_t k = 1; k < std::size(rings); ++k) {
            auto a = rings[k - 1], b = rings[k];
            float rise = std::abs(b.z - a.z) + std::abs(b.hx - a.hx);
            Mesh p = patch(150, std::max(1, int(rise / (k == 1 ? .19f : .22f))), concrete, caisson, [&](float u, float v) {
                float t = u == 1 ? 0 : u;
                Vec2 q = outline(t, lerpf(a.hx, b.hx, v), lerpf(a.hy, b.hy, v));
                return Vec3{q.x, q.y, lerpf(a.z, b.z, v)};
            });
            for (size_t i = 0; i < p.positions.size(); ++i) {
                Vec3 q = p.positions[i];
                Vec4 c = cast(q, p.normals[i], 3, -20, {.235f, .218f, .182f});
                // Tide band: bare wet concrete, green weed, then barnacles and mussels lower down.
                float n = .28f * fbm(q * 1.3f + drift, 4), fine = gradient_noise(q * 9);
                float wet = 1 - smoothstep(1.0f, 1.65f, q.z + n), weed = 1 - smoothstep(.55f, 1.15f, q.z + 1.4f * n), shell = 1 - smoothstep(-.05f, .4f, q.z + n);
                Vec3 col = c.xyz() * (1 - .45f * wet);
                col = lerp(col, Vec3{.04f, .052f, .022f} * (1 + .6f * fine), .85f * weed);
                col = lerp(col, Vec3{.075f, .07f, .058f} * (1 + 1.1f * fine), .8f * shell);
                p.vertex_albedo.push_back({vmax(col, Vec3(.01f)), lerpf(c.w, .16f, weed)});
                p.attrs[i].moisture = .5f * wet;
            }
            geom_ops::append_mesh(m, p);
        }
        pour(m, brick({-3.05f, -9.25f, 2.8f}, {3.05f, 9.25f, 3.125f}), .4f, 9, -20, concrete, caisson, .02f, {.225f, .21f, .178f});
        for (float s : ends) {
            pour(m, brick({-2.35f, s * plane - 1.95f, 3.05f}, {2.35f, s * plane + 1.95f, base - .22f}), .3f, base, -20, concrete, caisson, .05f, {.25f, .234f, .2f});
            pour(m, brick({-2.02f, s * plane - 1.62f, base - .28f}, {2.02f, s * plane + 1.62f, base - .015f}), .3f, base, -20, concrete, caisson, .04f, {.25f, .234f, .2f});
        }

        // Timber walers and rubbing piles stand off the flanks for passing hulls.
        Mesh& t = layer("Timber fender");
        for (float e : ends) {
            for (float z : {.75f, 1.75f}) box(t, at({e * 4.72f, 0, z}), {.3f, 13.2f, .32f}, timber, fender, .015f, .2f * z - .2f);
            for (int k = 0; k < 11; ++k) {
                Rng r(seed.child("fender", k + (e > 0 ? 20 : 0)));
                float y = -6.3f + 1.26f * k, lean = r.range(-.012f, .012f), shade = r.range(-.6f, .5f), top = r.range(2.05f, 2.4f);
                rod(t, {e * 5.04f, y, -.95f}, {e * (5.02f + lean), y + 4 * lean, top}, .17f, timber, fender, 16, shade);
                rod(t, {e * 4.5f, y, 1.75f}, {e * 5.24f, y, 1.75f}, .018f, zinc, rivets, 8);
            }
        }
        // Access ladder and guard rail on the coping.
        Mesh& l = layer("Pier ladder and guard rail");
        for (float o : ends) rod(l, {o * .22f + 1.5f, -10.62f + .1f, -1.2f}, {o * .22f + 1.5f, -10.62f + .1f, 4.0f}, .028f, zinc, rail, 8);
        for (int k = 0; k < 17; ++k) rod(l, {1.28f, -10.52f, -1 + .29f * k}, {1.72f, -10.52f, -1 + .29f * k}, .016f, zinc, rail, 8);
        constexpr int posts = 44;
        for (int k = 0; k < posts; ++k) {
            Vec2 a = outline(float(k) / posts, 4.1f, 10.3f), b = outline(float((k + 1) % posts) / posts, 4.1f, 10.3f);
            rod(l, {a.x, a.y, 2.98f}, {a.x, a.y, 4.08f}, .024f, zinc, rail, 8);
            if (std::abs(a.y) > 9.8f && a.x > .6f && a.x < 2.4f && a.y < 0) continue;
            for (float z : {3.52f, 4.06f}) rod(l, {a.x, a.y, z}, {b.x, b.y, z}, .02f, zinc, rail, 8);
        }
    }

    // Crossed wind-sea trains over a long swell. Short waves drop out where the grid cannot carry them.
    float wave(float x, float y, float cell) const {
        Vec3 p{x, y, 0};
        auto train = [&](float angle, float l, float a, float phase) {
            float s = x * std::cos(angle) + y * std::sin(angle) + .35f * l * fbm(p / (2.4f * l) + drift, 2);
            return a * smoothstep(.5f, .22f, cell / l) * std::sin(kTwoPi * s / l + phase);
        };
        float lull = .55f + .9f * saturate(.5f + fbm(p * .035f + drift, 3));
        float z = train(.75f, 17, .05f, 0) + train(.4f, 7.3f, .042f, 1) + train(1.15f, 4.1f, .03f, 2) + train(.1f, 2.3f, .017f, 3) + train(1.5f, 1.45f, .011f, 5);
        z += .035f * smoothstep(1.2f, .4f, cell) * fbm(p * Vec3{1.3f, .9f, 1} + drift, 4);
        // Wake eddies curl off the downstream cutwater.
        float wake = std::exp(-.06f * std::max(0.f, y - 10)) * smoothstep(9, 11.5f, y) * std::exp(-x * x / (9 + 1.4f * std::max(0.f, y - 9)));
        return lull * z + .05f * wake * smoothstep(1.2f, .3f, cell) * gradient_noise(p * 1.1f + drift);
    }
    void harbor() {
        MaterialId water = adjust(finish(B::ShallowWater, "harbor_water", {.019f, .042f, .037f}, .003f, .055f, {}), [](PhysicalMaterial& m) {
            m.transmittance = Spectrum12::from_rgb_and_nir({.3f, .5f, .45f}, .02f);
            m.bump_scale = 5;
            m.bump_strength = .13f;
        });
        constexpr float reach = 2900, k = 6.6f;
        auto stretch = [&](float u) { return reach * std::sinh(k * (2 * u - 1)) / std::sinh(k); };
        constexpr int n = 340;
        Mesh& tide = out.meshes.emplace_back(patch(n, n, water, sea, [&](float u, float v) {
            float x = stretch(u), y = stretch(v), cell = std::max(stretch(u + 1.f / n) - x, stretch(v + 1.f / n) - y);
            return Vec3{x, y, wave(x, y, std::abs(cell))};
        }));
        // No bed is modelled: the tide is optically deep, so the water body carries its own colour.
        for (Vec3 p : tide.positions) {
            // Silt plumes drift with the current, foam gathers in windrows, along the pier and in its wake.
            float plume = fbm(p * Vec3{.03f, .011f, 0} + drift, 4), ring = std::max(0.f, length(Vec2{p.x, p.y - clampf(p.y, -6, 6)}) - 4.6f);
            float windrow = smoothstep(.2f, .5f, fbm(Vec3{(p.x * .73f - p.y * .68f) * .4f, (p.x * .68f + p.y * .73f) * .045f, 3} + drift, 4));
            float wash = std::exp(-1.1f * ring) + .75f * std::exp(-.035f * std::max(0.f, p.y - 10) - p.x * p.x / (8 + .9f * std::max(0.f, p.y - 9))) * smoothstep(9, 12, p.y);
            // Thin curling filaments, broken into rafts.
            float lace = smoothstep(.72f, .98f, 1 - 2.2f * std::abs(fbm(p * Vec3{.95f, .6f, 1} + drift, 3)));
            float froth = saturate(.3f * windrow + wash) * lace * smoothstep(-.35f, .4f, gradient_noise(p * .55f - drift));
            plume += .16f * gradient_noise(Vec3{(p.x * .73f + p.y * .68f) * 1.1f, (p.x * .68f - p.y * .73f) * .4f, 7} + drift);
            Vec3 c = Vec3{.019f, .042f, .037f} * (1 + .9f * plume) + Vec3{.022f, .015f, .002f} * std::max(0.f, plume);
            c = lerp(c, Vec3{.3f, .33f, .32f}, .5f * froth);
            tide.vertex_albedo.push_back({c, .003f + .1f * froth});
        }
    }

    void build() {
        Mesh head = geom_ops::make_cylinder(.022f, .017f, .011f, 8, 1, red, rivets);
        geom_ops::append_mesh(head, geom_ops::make_cylinder(.017f, .006f, .007f, 8, 1, red, rivets), at(Z * .011f));
        rivet = stock("Button-head rivet", head, 9);
        Mesh nut = geom_ops::make_cylinder(.08f, .08f, .03f, 16, 1, red, rivets);
        geom_ops::append_mesh(nut, geom_ops::make_cylinder(.055f, .055f, .08f, 6, 1, red, rivets), at(Z * .03f));
        geom_ops::append_mesh(nut, geom_ops::make_cylinder(.032f, .03f, .17f, 12, 1, red, rivets), at(Z * .03f));
        anchor = stock("Anchor bolt", nut, 1);
        uint32_t panel = bayPrototype(), standard = lampPrototype();
        legs();
        portals();
        saddles();
        foundation();
        finger_joints();
        auto run = [&](int from, int to) {
            for (int i = from; i < to; ++i) place(panel, at(X * ((i + .5f) * bay)), Vec3(1 + tone("panel", i + 500, .09f)));
        };
        auto lamps = [&](float x) {
            for (float s : ends) place(standard, at({x, s * (lane + .52f), deck + .06f}) * yaw(s > 0 ? kPi : 0));
        };
        run(-panels / 2, panels / 2);
        for (float e : ends) lamps(e * 2.5f * bay);
        cables(-half, half);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.min.z = 0; // Frame on what stands above the tide.
        float reach = continuous ? 6 * half : half;
        if (continuous) {
            for (float e : ends) {
                run(e > 0 ? panels / 2 : -3 * panels, e > 0 ? 3 * panels : -panels / 2);
                for (int k = 1; k < 5; ++k) lamps(e * (2.5f + 5 * k) * bay);
                cables(e > 0 ? half : -reach, e > 0 ? reach : -half);
            }
        }
        roadway(-reach, reach);
        harbor();
        auto& h = out.terrain_hint;
        h.enabled = false;
        h.preferred_target_z = 17.5f;
        h.preferred_camera_dist = 60;
        out.estimated_mass_kg = 3.4e6 + 6200. * 2 * half;
        complete(0);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "suspension_bridge_tower_bay";
    out.category = "structure.bridge";
    out.meshes.reserve(48);
    float half = .5f * clampf(params.get_float("bay_length", 26), 22, 32);
    Tower tower{{out, seed, env}, half, params.get_float("continuous", 1) > .5f};
    tower.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("suspension_bridge_tower_bay", "structure.bridge",
                    "Stepped Art Deco suspension-bridge tower on a harbor caisson with wrapped main cables, suspenders and a stiffened deck bay", generate)
