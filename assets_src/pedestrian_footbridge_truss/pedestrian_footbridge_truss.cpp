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

// Straight prism along +Z over a convex counterclockwise section.
Mesh prism(const std::vector<Vec2>& p, float depth, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    size_t n = p.size();
    for (size_t i = 0; i < n; ++i) {
        Vec2 a = p[i], b = p[(i + 1) % n];
        uint32_t k = m.positions.size();
        for (auto [q, z] : {std::pair{a, 0.f}, {b, 0.f}, {b, depth}, {a, depth}}) {
            m.positions.push_back({q.x, q.y, z});
            m.uvs.push_back({q.x + q.y, z});
        }
        m.indices.insert(m.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
    }
    for (int top : {0, 1}) {
        uint32_t k = m.positions.size();
        for (auto q : p) {
            m.positions.push_back({q.x, q.y, top ? depth : 0});
            m.uvs.push_back(q);
        }
        for (uint32_t i = 1; i + 1 < n; ++i) m.indices.insert(m.indices.end(), {k, k + i + !top, k + i + top});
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

    uint32_t clast(Seed key, MaterialId mat, PartId part, int subdivisions) {
        RockOptions o;
        o.subdivisions = subdivisions;
        o.material = mat;
        o.part = part;
        o.fracture_strength = .4f;
        Mesh m = geom_ops::make_displaced_rock(key, Vec3(1), o);
        if (subdivisions > 2) {
            // Two joint sets and a bedding plane break the larger blocks into slabs and wedges.
            Rng r(key.child("joints"));
            float a = r.range(-.4f, .4f), b = r.range(-.35f, .35f), c = r.range(-.4f, .4f);
            Vec3 n1 = normalize(Vec3{1, a, b}), n2 = normalize(Vec3{c, .2f, 1});
            for (auto& p : m.positions) {
                float over = std::max({1.f, std::abs(dot(p, n1)) / .7f, std::abs(dot(p, n2)) / .55f, std::abs(p.y) / .74f});
                Vec3 q = p * 1.7f + drift;
                p *= 1.2f / over + .13f * fbm(q, 4) - .07f * std::abs(gradient_noise(q * 2.3f)) + .03f * fbm(q * 5, 3);
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
        }
        return stock("Broken rock", std::move(m), .5f);
    }

    // Blades bow outward from a shared crown. `straw` is the cured fraction.
    uint32_t tuft(Seed key, PartId part, int blades, float crown, float height, float straw) {
        Prototype p;
        p.name = "Grass";
        p.curves.resize(2);
        for (int k : {0, 1}) {
            p.curves[k].material = mat_id(k ? B::DryGrass : B::LiveGrass);
            p.curves[k].part = part;
        }
        Rng r(key);
        for (int i = 0; i < blades; ++i) {
            float angle = r.uniform() * kTwoPi, d = std::sqrt(r.uniform());
            Vec3 dir{std::cos(angle), std::sin(angle), 0}, root = dir * (d * crown) - Z * .02f;
            float tall = r.range(.5f, 1.1f), w = r.range(.0015f, .0036f), tone = r.range(-1, .7f);
            float h = height * tall * (1 - .25f * d);
            Vec3 bow = (dir * (.2f + .6f * d) + X * .12f) * h;
            int set = r.chance(straw);
            p.curves[set].add_strand({root, root + Z * (.5f * h) + bow * .16f, root + Z * (.82f * h) + bow * .55f,
                                      root + Z * ((1 - .45f * d * d) * h) + bow},
                                     {w, .9f * w, .6f * w, .0001f}, tone);
        }
        return stock(std::move(p));
    }

    // Straw share of the sward: cured by drought and by the cold half of the year.
    float cured() const {
        float summer = 1 - smoothstep(.12f, .5f, std::abs(env.season - .42f));
        return saturate(.75f - .5f * summer - .35f * (env.moisture - .25f));
    }
    bool leafless() const { return env.season < .12f || env.season > .88f; }

    // A dome of forking twigs with leaves crowded towards the light.
    uint32_t shrub(Seed key, PartId part, MaterialId leaf, float leaf_size, int stems, float spread) {
        Prototype p;
        p.name = "Bank scrub";
        Mesh leaves;
        leaves.default_material = leaf;
        leaves.default_part = part;
        leaves.double_sided = true;
        CurveSet wood;
        wood.type = CurveSet::CurveType::RoundBSpline;
        wood.material = mat_id(B::PonderosaBarkOuter);
        wood.part = part;
        for (int i = 0; i < stems; ++i) {
            Rng r(key.child("stem", i));
            Vec2 d = r.disk();
            float rim = length(d), height = r.range(.7f, 1.f) * std::sqrt(std::max(.08f, 1 - .8f * rim * rim)), tint = r.range(-.6f, .3f);
            Vec3 tip{d.x * spread, d.y * spread, height}, mid = tip * Vec3{.45f, .45f, .52f}, root{d.x * .1f, d.y * .1f, -.03f};
            wood.add_strand({root, mid, tip}, {.013f, .008f, .002f}, tint);
            for (int k = 0; k < 24; ++k) {
                Vec3 away = r.unit_sphere();
                float t = std::sqrt(r.uniform()), off = r.uniform();
                Vec3 base = lerp(mid, tip, t) + away * (.13f * off), dir = normalize(away + Z * .7f + Vec3{d.x, d.y, 0} * .6f);
                Vec3 side = normalize(cross(dir, r.unit_sphere())), lift = cross(side, dir);
                float s = leaf_size * r.range(.6f, 1.15f), tone = r.range(-.9f, .9f);
                uint32_t v = leaves.positions.size();
                leaves.positions.insert(leaves.positions.end(), {base, base + dir * (.5f * s) + side * (.27f * s) + lift * (.06f * s), base + dir * s,
                                                                 base + dir * (.5f * s) - side * (.27f * s) + lift * (.06f * s)});
                leaves.uvs.insert(leaves.uvs.end(), {{.5f, 0}, {1, .5f}, {.5f, 1}, {0, .5f}});
                leaves.indices.insert(leaves.indices.end(), {v, v + 1, v + 2, v, v + 2, v + 3});
                SurfaceAttrs a;
                a.color_jitter = tone;
                leaves.attrs.insert(leaves.attrs.end(), 4, a);
            }
        }
        geom_ops::compute_tangents(leaves);
        if (env.burn_severity < .55f && !leafless()) p.meshes.push_back(std::move(leaves));
        p.curves.push_back(std::move(wood));
        return stock(std::move(p));
    }

    // Unit-height conifer: whorled limbs droop with age and carry flat sprays.
    uint32_t conifer(Seed key, PartId part, MaterialId needle, float girth) {
        Prototype p;
        p.name = "Bank conifer";
        CurveSet wood, green;
        wood.type = CurveSet::CurveType::RoundBSpline;
        wood.material = mat_id(B::PonderosaBarkOuter);
        green.material = needle;
        wood.part = green.part = part;
        Rng r(key);
        float bend = r.range(-.012f, .012f);
        auto stem = [&](float t) { return Vec3{bend * std::sin(3 * t), bend * std::sin(2 * t + 1), t - .02f}; };
        wood.add_strand({stem(0), stem(.3f), stem(.65f), stem(1.01f)}, {.0135f, .0105f, .006f, .0008f});
        float angle = 0;
        for (int i = 0; i < 215; ++i) {
            float t = .1f + .88f * i / 215.f;
            angle += 2.4f + r.range(-.3f, .3f);
            float reach = girth * std::pow(1.02f - t, .8f) * r.range(.62f, 1.08f) * smoothstep(.04f, .3f, t);
            if (r.chance(.06f + .1f * wear)) continue;
            Vec3 dir{std::cos(angle), std::sin(angle), 0}, side{-dir.y, dir.x, 0}, root = stem(t);
            float sag = .42f * (1 - t) - .22f;
            auto limb = [&](float u) { return root + dir * (reach * u) - Z * (reach * (sag * u + .22f * u * u - .3f * u * u * u)); };
            wood.add_strand({root, limb(.5f), limb(1)}, {.0022f, .0014f, .0004f}, r.range(-.5f, .5f));
            for (int k = 0; k < 13; ++k) {
                float u = .16f + .84f * (k + r.uniform()) / 13, tone = r.range(-.8f, .8f), flank = k % 2 ? 1.f : -1.f;
                float l = reach * (.5f - .33f * u) * r.range(.7f, 1.2f), hang = r.range(.05f, .4f), w = r.range(.0026f, .0048f);
                Vec3 a = limb(u), b = a + (side * flank + dir * .75f) * (l * .55f) - Z * (l * hang * .3f), c = a + (side * flank + dir * .9f) * l - Z * (l * hang);
                if (env.burn_severity < .6f) green.add_strand({a, b, c}, {.5f * w, w, .0003f}, tone);
                if (env.burn_severity < .6f) green.add_strand({lerp(a, b, .5f), b + Z * (.22f * l) + dir * (.2f * l), c + dir * (.18f * l)}, {.5f * w, .8f * w, .0003f}, -tone);
            }
        }
        p.curves.push_back(std::move(wood));
        if (!green.empty()) p.curves.push_back(std::move(green));
        return stock(std::move(p));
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

// Stream corridor along Y. Abutments at |x| = toe hold a bench below the end spans.
struct Site {
    float bed, stage, inner, run;         // Channel section: floor, water level, half floor width, bank run
    float straight, sway;                 // Straight reach below the span, then the meander amplitude
    float toe, side, wing, bench;         // Retained corner, wing length along Y and earth level at the wall
    float road;                           // Half width kept clear of growth along X
    Vec3 turf, silt, gravel;              // Linear ground colours
    int boulders, cobbles, tufts, scrub, trees;
    float block, tall, swell;             // Largest boulder radius, conifer height, meadow relief
};

struct Creekside : Kit {
    static constexpr float breadth = 58, extent = 86; // Half size of the modelled ground
    Site site;
    PartId stream = 0, alluvium = 0, stone = 0, grass = 0, brush = 0, woods = 0;

    float thalweg(float y) const {
        float d = std::max(0.f, std::abs(y) - site.straight);
        return (y > 0 ? 1.f : -1.f) * site.sway * std::sin(d / 12.5f) * smoothstep(0, 13, d);
    }
    float section(float x, float y) const {
        Vec3 p{x, y, 0};
        float d = std::abs(x - thalweg(y));
        float slump = 1.1f * saturate(.5f + 1.3f * fbm(p * .33f - drift, 3));
        float t = saturate((d + slump - site.inner) / site.run);
        float rise = lerpf(site.bed, 0, t * t * (3 - 2 * t));
        float bar = fbm(p * Vec3{.42f, .19f, 1} + drift, 4);
        float floor = site.bed + .55f * smoothstep(.45f * site.inner, 1.2f * site.inner, d) + .75f * std::max(-.3f, bar) + .06f * gradient_noise(p * 2.7f);
        float rough = std::sin(kPi * t) * (.75f * fbm(p * .8f + drift, 4) + .16f * gradient_noise(p * 2.1f - drift));
        return std::max(floor, rise + rough);
    }
    // Positive on the fill side of the breast wall and its splayed wings.
    float retained(float x, float y) const { return std::abs(x) - site.toe - .5f * std::max(0.f, std::abs(y) - site.side); }
    float ground(float x, float y) const {
        Vec3 p{x, y, 0};
        float off = std::abs(y) - site.road, reach = std::abs(y) - site.side;
        float swell = smoothstep(.2f, 9, off) * site.swell * (.2f + saturate(.5f + fbm(p * .09f + drift, 3)));
        float field = swell + .035f * smoothstep(-.3f, .8f, off) * fbm(p * 1.4f + drift, 3);
        float low = std::min(section(x, y), 0.f) + field * smoothstep(site.inner, site.inner + site.run, std::abs(x - thalweg(y)));
        if (reach > site.wing) return low;
        float cap = lerpf(site.bench, .02f, smoothstep(.1f, site.wing, reach));
        low = std::min(low, cap + .12f * fbm(p * .8f + drift, 3));
        return lerpf(low, field, smoothstep(.12f, .5f, retained(x, y)));
    }
    bool built(float x, float y, float margin = 0) const {
        float s = retained(x, y), reach = std::abs(y) - site.side;
        if (s > -.15f - margin && s < .75f + margin && reach < site.wing + margin) return true;
        return s > 0 && std::abs(y) < site.road + margin;
    }

    static float margin(float x, float y) { return std::min(breadth - std::abs(x), extent - std::abs(y)); }

    void excavate() {
        auto& h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 0;
        h.patch_radius = 60;
        h.slope_deg = 0;
        h.relief_amplitude = .06f;
        h.scatter_grass = false;
        auto cut = [&](CutoutVolume::Kind kind, Vec3 c, Vec3 dir, float dx, float dy, float level, float blend) {
            CutoutVolume v;
            v.kind = kind;
            v.center = c;
            v.axis_y = dir;
            v.axis_x = cross(dir, Z);
            v.half_extents = {dx, dy, 1};
            v.target_z = level;
            v.blend_width = blend;
            v.surface_material = mat_id(B::MossLichen);
            out.cutouts.push_back(v);
        };
        cut(CutoutVolume::Kind::FlattenPad, {}, Y, breadth - 1, extent - 1, -.16f, 3);
        for (float s : ends) cut(CutoutVolume::Kind::FlattenPad, {s * (site.toe + 45.5f), 0, 0}, Y, 45, site.road + .3f, -.12f, 4);
        for (int k = -15; k < 15; ++k) {
            float y0 = 6.f * k, y1 = y0 + 6;
            Vec3 a{thalweg(y0), y0, 0}, b{thalweg(y1), y1, 0};
            bool near = std::abs(y0 + y1) < 2 * extent - 8;
            // Below the detailed bank mesh the coarse trough only has to stay out of sight.
            cut(CutoutVolume::Kind::ChannelTrough, (a + b) * .5f, normalize(b - a), near ? site.inner + site.run + .4f : site.inner,
                (near ? .72f : .56f) * length(b - a), site.bed - .45f, near ? .8f : site.run);
        }
        // Benches in front of the breast walls and the wedges along the splayed wings.
        for (int k = -6; k <= 6; ++k) {
            float reach = std::max(0.f, (std::abs(k) - 1) * site.wing / 5), y = k ? std::copysign(site.side + reach, float(k)) : 0;
            cut(CutoutVolume::Kind::ChannelTrough, {0, y, 0}, Y, site.toe + .5f * reach + .22f, k ? .12f * site.wing : site.side,
                lerpf(site.bench, 0, reach / site.wing) - .55f, .22f);
        }
    }

    void corridor() {
        stream = out.register_part("Creek", "water.stream");
        alluvium = out.register_part("Banks and gravel bars", "terrain.sediment");
        stone = out.register_part("Boulders and cobbles", "terrain.rock");
        grass = out.register_part("Bank grasses", "vegetation.grass");
        brush = out.register_part("Riparian scrub", "vegetation.shrub");
        woods = out.register_part("Conifers", "vegetation.tree");
        MaterialId flow = adjust(finish(B::ShallowWater, "creek_water", {.013f, .021f, .016f}, .002f, .05f, {}), [](PhysicalMaterial& m) {
            m.transmittance = Spectrum12::from_rgb_and_nir({.5f, .66f, .6f}, .03f);
            m.bump_strength = .11f;
        });
        out.meshes.push_back(patch(56, 900, flow, stream, [&](float u, float v) {
            float t = 2 * v - 1, y = 88 * t * (.35f + .65f * t * t), x = thalweg(y) + (2 * u - 1) * (site.inner + .55f * site.run);
            Vec3 p{x, y, 0};
            float riffle = smoothstep(.02f, .42f, gradient_noise(p * .21f - drift));
            float chop = gradient_noise(p * Vec3{4.6f, 2.2f, 1}) + .5f * gradient_noise(p * 10);
            return Vec3{x, y, site.stage + (.005f + .02f * riffle) * chop};
        }));

        MaterialId sod = adjust(finish(B::PineDuffLitter, "sod/ground", site.turf, .36f, .95f, {.09f, .078f, .045f}), [](PhysicalMaterial& m) { m.combustibility = .5f; });
        MaterialId till = finish(B::GravelRoad, "bank_till/ground", site.gravel, .19f, .92f, {.085f, .075f, .055f});
        Mesh& m = out.meshes.emplace_back(patch(300, 350, sod, alluvium, [&](float u, float v) {
            float x = (2 * u - 1), y = (2 * v - 1);
            x = breadth * x * (.6f + .4f * x * x);
            y = extent * y * (.47f + .53f * y * y);
            float rim = smoothstep(3.5f, 0, margin(x, y));
            return Vec3{x, y, lerpf(ground(x, y), std::min(ground(x, y), 0.f) - .26f, rim)};
        }));
        m.name = "Creek banks";
        float straw = cured();
        std::vector<MaterialId> cover;
        Vec3 far = out.custom_materials.get(mat_id(B::MossLichen)).reflectance.to_linear_srgb();
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], q = p + drift;
            float mottle = fbm(q * .55f, 4), fleck = gradient_noise(q * 5.1f), over = p.z - site.stage;
            float steep = smoothstep(.93f, .74f, m.normals[i].z);
            float bare = saturate(std::max(1 - smoothstep(.45f, 1.5f, over + 1.1f * mottle), .85f * steep));
            float cobble = saturate(1 - smoothstep(.15f, 1.05f, over + .9f * mottle) + .6f * steep * smoothstep(-.05f, .3f, mottle));
            Vec3 lawn = lerp(site.turf, Vec3{.165f, .135f, .073f}, .6f * straw * saturate(.6f + 1.6f * mottle)) * (1 + .5f * mottle + .22f * fleck);
            Vec3 earth = lerp(site.silt * (1 + .8f * mottle + .3f * fleck), site.gravel * (1 + .75f * fleck + .7f * mottle), cobble);
            float soaked = 1 - smoothstep(-.02f, .16f, over + .1f * mottle);
            Vec3 c = lerp(lawn, earth, bare) * (1 - .52f * soaked);
            float rim = smoothstep(19, 3, margin(p.x, p.y) - 11 * mottle);
            c = lerp(c, far * (1.4f - .4f * rim + .3f * mottle * (1 - rim)), rim * (1 - bare));
            m.vertex_albedo.push_back({vmax(c, Vec3(.012f)), lerpf(lerpf(.34f, .3f, straw), 1.25f * luminance(earth), bare) * (1 - .6f * soaked)});
            m.attrs[i].moisture = .5f * soaked;
            // Dither into the shader of the surrounding terrain.
            bool meadow = rim + .4f * fleck > .55f;
            cover.push_back(bare > .5f ? till : meadow ? mat_id(B::MossLichen) : sod);
        }
        for (size_t f = 0; f < m.triangle_count(); ++f) m.face_materials.push_back(cover[m.indices[3 * f]]);
    }

    // Growth and rock keep out of the photographer's line from the downstream side.
    template <class Clear> void scatter(MaterialId rubble, MaterialId needle, MaterialId leaf, Clear clear) {
        std::array<uint32_t, 7> blocks;
        for (int i = 0; i < 7; ++i) blocks[i] = clast(seed.child("block", i), i == 5 ? mat_id(B::SierraGraniteMossy) : rubble, stone, i < 3 ? 4 : 3);
        std::array<uint32_t, 5> pebbles;
        for (int i = 0; i < 5; ++i) pebbles[i] = clast(seed.child("pebble", i), i % 2 ? mat_id(B::GravelRoad) : rubble, stone, 1);
        auto rock = [&](Rng& r, float x, float y, float size, uint32_t id) {
            float flat = r.range(.5f, .88f), narrow = r.range(.62f, 1.f), spin = r.uniform() * kTwoPi, lean = r.range(-.25f, .25f), tone = r.range(.55f, 1.1f), warm = r.range(.94f, 1.07f);
            float z = ground(x, y);
            place(id, at({x, y, z + size * flat * .22f}) * yaw(spin) * Mat4::rotation_x(lean) * Mat4::scale({size, size * narrow, size * flat}),
                  Vec3{tone * warm, tone, tone / warm}, .55f * smoothstep(site.stage + .25f, site.stage, z));
        };
        for (int i = 0; i < site.boulders; ++i) {
            Rng r(seed.child("boulder", i));
            float t = r.range(-1, 1), y = 34 * t * (1 + .9f * t * t * t * t), wide = r.normal(0, .72f), u = r.uniform();
            float x = thalweg(y) + wide * (site.inner + .7f * site.run), size = .14f + site.block * std::pow(u, 3.4f);
            int kind = r.range_int(0, 6);
            // The current sweeps the thread of the stream clear of all but the largest blocks.
            if (built(x, y, size) || clear(x, y, size) || (std::abs(wide) < .35f && u < .8f)) continue;
            if (ground(x, y) > -.5f && r.chance(.88f)) continue;
            rock(r, x, y, size, blocks[kind]);
        }
        for (int i = 0; i < site.cobbles; ++i) {
            Rng r(seed.child("cobble", i));
            float t = r.range(-1, 1), y = 33 * t * (1 + .7f * t * t * t * t), u = r.uniform(), x = thalweg(y) + r.normal(0, .6f) * (site.inner + .55f * site.run), size = .025f + .16f * std::pow(u, 3.2f);
            int kind = r.range_int(0, 4);
            if (built(x, y, .05f) || clear(x, y, .1f) || !r.chance(.62f + gradient_noise({x * .8f, y * .8f, 5}))) continue;
            rock(r, x, y, size, pebbles[kind]);
        }
        std::array<uint32_t, 6> clumps;
        float dry = cured();
        for (int i = 0; i < 6; ++i) clumps[i] = tuft(seed.child("tussock", i), grass, 110, i < 3 ? .22f : .13f, i < 3 ? .26f : .5f, saturate(dry + (i % 3 - 1) * .2f));
        for (int i = 0; i < site.tufts; ++i) {
            Rng r(seed.child("sward", i));
            Vec2 d = r.disk();
            float x = 46 * d.x, y = 46 * d.y, clump = fbm(Vec3{x, y, 0} * .45f + drift, 3), pick = r.uniform();
            if (built(x, y) || clear(x, y, .1f)) continue;
            float z = ground(x, y), over = z - site.stage, bare = over < .5f ? .985f : over < 1.3f ? .7f : .12f;
            if (pick < bare || !r.chance(saturate(.62f + 1.3f * clump) * (1 - .9f * env.burn_severity))) continue;
            float size = r.range(.55f, 1.25f) * (1 + .5f * clump), spin = r.uniform() * kTwoPi, tone = r.range(.55f, 1.05f);
            int kind = r.range_int(0, 5);
            place(clumps[kind], at({x, y, z - .015f}) * yaw(spin) * Mat4::scale({size, size, size * (1 - .6f * env.snow_load)}), Vec3{tone * .95f, tone, tone * .82f});
        }
        std::array<uint32_t, 3> bushes;
        for (int i = 0; i < 3; ++i) bushes[i] = shrub(seed.child("bush", i), brush, leaf, .085f, 85, .8f);
        for (int i = 0; i < site.scrub; ++i) {
            Rng r(seed.child("thicket", i));
            float y = r.range(-54, 54), flank = r.chance(.5f) ? 1.f : -1.f;
            float x = thalweg(y) + flank * (site.inner + site.run * r.range(.55f, 1.5f)), size = r.range(.45f, 1.45f);
            float spin = r.uniform() * kTwoPi, tone = r.range(.65f, 1.1f);
            if (built(x, y, .8f * size) || clear(x, y, size) || (y > 0 && y < 24 && size > .9f) || !r.chance(.5f + 1.6f * gradient_noise(Vec3{x, y, 0} * .16f + drift))) continue;
            place(bushes[i % 3], at({x, y, ground(x, y) - .06f}) * yaw(spin) * Mat4::scale({size, size, size * 1.1f}), Vec3{tone, tone, tone * .9f});
        }
        if (!site.trees) return;
        std::array<uint32_t, 3> pines;
        for (int i = 0; i < 3; ++i) pines[i] = conifer(seed.child("conifer", i), woods, needle, .15f + .03f * i);
        for (int i = 0; i < site.trees; ++i) {
            Rng r(seed.child("stand", i));
            float angle = r.uniform() * kTwoPi, radius = 27 + 62 * std::sqrt(r.uniform()), x = radius * std::cos(angle), y = radius * std::sin(angle);
            float size = site.tall * r.range(.45f, 1.15f), spin = r.uniform() * kTwoPi, tone = r.range(.6f, 1.05f);
            bool sight = (y > 0 && std::abs(x - .3f * y) < 46) || (y < 0 && y > -60 && x < 0 && std::abs(x - .8f * y) < 24);
            if (sight || std::abs(y) < site.road + 5 || std::abs(x - thalweg(y)) < site.inner + .9f * site.run) continue;
            float z = margin(x, y) > 3 ? ground(x, y) : -.1f;
            place(pines[i % 3], at({x, y, z}) * yaw(spin) * Mat4::scale({size, size, size}), Vec3(tone));
        }
    }
};

struct Footbridge : Creekside {
    float half, width;                        // Half span between bearings, clear width between trusses
    static constexpr int panels = 10;
    float bay = 2 * half / panels, plane = .5f * width + .13f;
    static constexpr float deckTop = .2f, rise = .42f;

    PartId path = out.register_part("Approach path", "path.surface");
    PartId truss = out.register_part("Arched truss members", "bridge.truss");
    PartId floor = out.register_part("Floor beams and stringers", "bridge.floor_system");
    PartId deck = out.register_part("Timber deck planks", "bridge.deck");
    PartId rail = out.register_part("Timber handrails", "bridge.handrail");
    PartId mesh = out.register_part("Galvanized safety mesh", "bridge.guard");
    PartId abutment = out.register_part("Concrete abutments", "bridge.abutment");
    PartId bolts = out.register_part("Bolts and deck screws", "hardware.fastener");
    PartId bollard = out.register_part("Entry bollards", "path.bollard");

    MaterialId corten = finish(B::RustedSteel, "weathering_steel", {.058f, .035f, .025f}, .13f, .8f, {.05f, .029f, .02f});
    MaterialId zinc = finish(B::GalvanizedSteel, "galvanized_mesh", {.3f, .31f, .315f}, .24f, .5f, {.17f, .12f, .08f});
    MaterialId plank = finish(B::LimeMortar, "weathered_ipe", {.185f, .152f, .117f}, .31f, .8f, {.1f, .086f, .068f});
    MaterialId oak = finish(B::LimeMortar, "oiled_handrail", {.215f, .132f, .068f}, .36f, .55f, {.12f, .085f, .055f});
    MaterialId stone_cast = cement("abutment_concrete");
    MaterialId brushed = finish(B::CastConcrete, "broomed_path", {.245f, .232f, .202f}, .275f, .84f, {.12f, .11f, .09f});
    MaterialId film = coating("bollard_paint", {.016f, .03f, .024f}, .05f, .42f);
    MaterialId band = finish(B::DefaultNeutral, "reflective_band", {.62f, .61f, .57f}, .62f, .35f, {.25f, .22f, .18f});
    MaterialId rubber = finish(B::DefaultNeutral, "bearing_neoprene", {.028f, .028f, .029f}, .035f, .75f, {.06f, .055f, .05f});
    uint32_t bolt = 0, screw = 0;

    // Camber of the deck and the bowed upper chord above it.
    float camber(float x) const { return rise * (1 - (x * x) / (half * half)); }
    float bow(float x) const { return 1.18f + 1.2f * (1 - (x * x) / (half * half)); }
    Vec3 low(float x, float s) const { return {x, s * plane, camber(x) - .1f}; }
    Vec3 high(float x, float s) const { return {x, s * plane, camber(x) + deckTop + bow(x)}; }

    // Square hollow section with rounded corners.
    static Mesh tube(float w, float d, float l, MaterialId mat, PartId part) {
        std::vector<Vec2> c;
        float r = .16f * std::min(w, d);
        for (int q = 0; q < 4; ++q)
            for (int k = 0; k < 3; ++k) {
                float a = kHalfPi * (q + k / 2.f), sx = q == 0 || q == 3 ? 1.f : -1.f, sy = q < 2 ? 1.f : -1.f;
                c.push_back({sx * (w / 2 - r) + r * std::cos(a), sy * (d / 2 - r) + r * std::sin(a)});
            }
        return prism(c, l, mat, part);
    }
    void hollow(Mesh& m, Vec3 a, Vec3 b, float across, float deep, float tint) const {
        Vec3 d = normalize(b - a), side = Y;
        geom_ops::append_mesh(m, tube(across, deep, length(b - a), corten, truss), Mat4::from_basis(side, cross(d, side), d, a), tint);
    }
    float tone(const char* tag, int i, float amount) const { return amount * (2 * Rng(seed.child(tag, i)).uniform() - 1); }

    void frames() {
        Mesh head = geom_ops::make_cylinder(.02f, .02f, .004f, 12, 1, zinc, bolts);
        geom_ops::append_mesh(head, geom_ops::make_cylinder(.013f, .013f, .012f, 6, 1, zinc, bolts), at({0, 0, .004f}));
        bolt = stock("Hex bolt", head);
        screw = stock("Deck screw", geom_ops::make_cylinder(.0055f, .005f, .0012f, 8, 1, zinc, bolts), 3);
        for (float s : ends) {
            Mesh& m = layer("Arched Pratt truss");
            int key = s > 0 ? 50 : 0;
            constexpr int fine = 4;
            for (int i = 0; i < panels * fine; ++i) {
                float x0 = -half + bay * i / fine, x1 = x0 + bay / fine;
                // Butt welds show as faint dressed bands.
                hollow(m, low(x0, s), low(x1, s), .15f, .15f, tone("low", key + i / 8, .3f));
                hollow(m, high(x0, s), high(x1, s), .15f, .13f, tone("high", key + i / 8, .3f));
            }
            for (int i = 0; i <= panels; ++i) {
                float x = -half + bay * i;
                bool end = i == 0 || i == panels;
                hollow(m, low(x, s) + Z * .05f, high(x, s) - Z * .05f, end ? .15f : .1f, end ? .15f : .1f, tone("post", key + i, .4f));
                // Welded cap closes the end of the chord.
                if (end) for (Vec3 p : {low(x, s), high(x, s)}) box(m, at(p), {.17f, .155f, .155f}, corten, truss, .008f);
                if (i == panels) continue;
                bool left = 2 * i < panels;
                Vec3 a = left ? high(x, s) : low(x, s), b = left ? low(x + bay, s) : high(x + bay, s), d = normalize(b - a) * .09f;
                hollow(m, a + d, b - d, .075f, .075f, tone("web", key + i, .5f));
            }
            for (int i = 1; i < panels; ++i) {
                float x = -half + bay * i;
                for (bool top : {false, true}) {
                    Vec3 p = top ? high(x, s) : low(x, s);
                    for (float t : ends) box(m, at(p + Vec3{0, t * .079f, top ? -.12f : .12f}), {.26f, .008f, .2f}, corten, truss, .001f, .1f);
                    for (int k = 0; k < 4; ++k)
                        place(bolt, at(p + Vec3{(k % 2 ? 1.f : -1.f) * .085f, s * .083f, (top ? -.12f : .12f) + (k < 2 ? .05f : -.05f)}) * Mat4::rotation_x(-s * kHalfPi), Vec3(.8f));
                }
            }
        }
        Mesh& m = layer("Floor frame");
        for (int i = 0; i <= 2 * panels; ++i) {
            float x = -half + .5f * bay * i, z = camber(x) - .1f;
            box(m, at({x, 0, z}), {.1f, 2 * plane - .15f, i % 2 ? .1f : .17f}, corten, floor, .004f, tone("beam", i, .3f));
        }
        for (float y : {-.36f * width, -.12f * width, .12f * width, .36f * width})
            for (int i = 0; i < 2 * panels; ++i) {
                float x0 = -half + .5f * bay * i, x1 = x0 + .5f * bay;
                bar(m, {x0, y, camber(x0) + deckTop - .13f}, {x1, y, camber(x1) + deckTop - .13f}, .075f, .16f, corten, floor, 0, Z, 0);
            }
        for (int i = 0; i < panels; ++i) {
            float x0 = -half + bay * i, x1 = x0 + bay;
            for (float s : ends) rod(m, {x0, -s * (plane - .08f), camber(x0) - .15f - .01f * s}, {x1, s * (plane - .08f), camber(x1) - .15f - .01f * s}, .012f, corten, floor, 8);
        }
    }

    // Colour a board from its own cut: grain runs along Y, traffic polishes the middle.
    void grain(Mesh& m, Vec3 base, float shade, Vec3 shift, float walk) const {
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], q = p + shift;
            float line = gradient_noise(q * Vec3{46, 1.6f, 9}) + .5f * gradient_noise(q * Vec3{17, .7f, 5});
            float worn = walk * std::exp(-1.7f * p.y * p.y);
            Vec3 c = base * (shade * (1 + .5f * line + .3f * gradient_noise(q * 1.7f)));
            c = lerp(c, Vec3{.23f, .195f, .152f} * shade, .45f * worn);
            m.vertex_albedo.push_back({vmax(c, Vec3(.02f)), 1.75f * luminance(c)});
        }
    }

    void planking() {
        Mesh& m = layer("Deck planks");
        constexpr float pitch = .147f;
        int n = int(2 * half / pitch);
        float wide = .5f * width - .015f;
        for (int i = 0; i < n; ++i) {
            Rng r(seed.child("plank", i));
            float x = -half + (i + .5f) * 2 * half / n, lift = r.range(0, .0035f), cup = r.range(-.0025f, .003f), trim0 = r.range(0, .012f), trim1 = r.range(0, .012f), shade = r.range(.68f, 1.2f), red = r.range(.95f, 1.1f);
            float slope = -2 * rise * x / (half * half), z = camber(x) + deckTop - .024f + lift;
            Mat4 f = at({x, 0, z}) * Mat4::rotation_y(-std::atan(slope));
            Mesh b = patch(6, 14, plank, deck, [&](float u, float v) {
                float a = 2 * u - 1, y = lerpf(-wide + trim0, wide - trim1, v);
                return Vec3{a * .069f, y, .024f - .004f * std::pow(std::abs(a), 6.f) + cup * a * a};
            });
            for (float s : ends) {
                geom_ops::append_mesh(b, patch(1, 14, plank, deck, [&](float u, float v) {
                    float t = s > 0 ? 1 - u : u;
                    return Vec3{s * .069f, lerpf(-wide + trim0, wide - trim1, v), lerpf(-.02f, .02f + cup, t)};
                }));
                geom_ops::append_mesh(b, patch(1, 1, plank, deck, [&](float u, float v) {
                    float t = s > 0 ? 1 - u : u;
                    return Vec3{(1 - 2 * t) * .069f, s * wide - (s > 0 ? trim1 : -trim0), lerpf(-.02f, .021f + cup, v)};
                }));
            }
            Vec3 shift = r.unit_sphere() * 31;
            grain(b, Vec3{.185f * red, .152f, .117f / red}, shade, shift, 1);
            // The ends and edges stay damp and dark.
            geom_ops::append_mesh(m, b, f);
            for (float y : {-.36f * width, .12f * width, .36f * width, -.12f * width})
                for (float o : ends) place(screw, f * at({o * .036f, y, .0225f + cup * .28f}), Vec3(.7f));
        }
    }

    void guards() {
        Mesh& timber = layer("Handrails");
        Mesh& steel = layer("Mesh frames and brackets");
        CurveSet wire;
        wire.name = "Welded wire mesh";
        wire.type = CurveSet::CurveType::RoundBSpline;
        wire.material = zinc;
        wire.part = mesh;
        for (float s : ends) {
            float y = s * (plane - .115f), low_z = deckTop + .1f, high_z = deckTop + 1.02f;
            for (int i = 0; i < panels; ++i) {
                float x0 = -half + bay * i + .07f, x1 = x0 + bay - .14f;
                auto p = [&](float x, float z) { return Vec3{x, y, camber(x) + z}; };
                auto side = [&](Vec3 a, Vec3 b) { bar(steel, a, b, .025f, .04f, zinc, mesh, 0, Z, .002f); };
                side(p(x0, low_z), p(x1, low_z));
                side(p(x0, high_z), p(x1, high_z));
                bar(steel, p(x0, low_z), p(x0, high_z), .025f, .04f, zinc, mesh, 0, X, .002f);
                bar(steel, p(x1, low_z), p(x1, high_z), .025f, .04f, zinc, mesh, 0, X, .002f);
                for (float x = x0 + .05f; x < x1 - .02f; x += .0508f) wire.add_strand({p(x, low_z), p(x, high_z)}, {.0021f, .0021f});
                for (float z = low_z + .0508f; z < high_z - .02f; z += .0508f)
                    wire.add_strand({p(x0, z) + Y * .004f, p(lerpf(x0, x1, .33f), z) + Y * .004f, p(lerpf(x0, x1, .67f), z) + Y * .004f, p(x1, z) + Y * .004f}, {.0021f, .0021f, .0021f, .0021f});
                for (float z : {low_z + .02f, high_z - .02f})
                    for (float x : {x0 + .02f, x1 - .02f}) box(steel, at(p(x, z) + Y * (s * .05f)), {.05f, .08f, .05f}, zinc, mesh);
            }
            // Bevelled oak grip in lengths butted over the brackets.
            for (int i = 0; i < panels / 2; ++i) {
                Rng r(seed.child("grip", i + (s > 0 ? 9 : 0)));
                float x0 = -half - .04f + 2 * bay * i, x1 = i + 1 == panels / 2 ? half + .04f : x0 + 2 * bay - .004f, shade = r.range(.8f, 1.15f);
                Vec3 shift = r.unit_sphere() * 23;
                constexpr Vec2 section[] = {{-.03f, .056f}, {-.055f, .036f}, {-.055f, -.03f}, {-.04f, -.05f}, {.04f, -.05f}, {.055f, -.03f}, {.055f, .036f}, {.03f, .056f}};
                for (int k = 0; k < 8; ++k) {
                    Mesh b = patch(70, 1, oak, rail, [&](float u, float v) {
                        float x = lerpf(x0, x1, u);
                        Vec2 a = section[k], c = section[(k + 1) % 8], q = v == 0 ? a : c;
                        return Vec3{x, y - s * .1f + q.x, camber(x) + deckTop + 1.12f + q.y};
                    });
                    for (size_t j = 0; j < b.positions.size(); ++j) {
                        Vec3 q = b.positions[j] + shift;
                        float line = gradient_noise(q * Vec3{1.4f, 60, 60}) + .6f * gradient_noise(q * Vec3{3, 23, 23});
                        Vec3 c = lerp(Vec3{.215f, .132f, .068f}, Vec3{.2f, .172f, .135f}, saturate(.35f * wear + .5f * line * wear)) * (shade * (1 + .3f * line));
                        b.vertex_albedo.push_back({vmax(c, Vec3(.02f)), 1.9f * luminance(c)});
                    }
                    geom_ops::append_mesh(timber, b);
                }
            }
            for (int i = 0; i <= panels; ++i) {
                float x = -half + bay * i, z = camber(x) + deckTop;
                bar(steel, {x, s * (plane - .05f), z + .98f}, {x, y - s * .1f, z + 1.065f}, .05f, .012f, corten, rail);
                box(steel, at({x, y - s * .1f, z + 1.066f}), {.14f, .07f, .008f}, corten, rail, .001f);
            }
            // Kick rail along the deck edge.
            for (int i = 0; i < 2 * panels; ++i) {
                float x0 = -half + .5f * bay * i, x1 = x0 + .5f * bay;
                bar(steel, {x0, y - s * .02f, camber(x0) + deckTop + .06f}, {x1, y - s * .02f, camber(x1) + deckTop + .06f}, .012f, .1f, corten, truss, 0, Z, 0);
            }
        }
        out.curves.push_back(std::move(wire));
    }

    void abutments() {
        Mesh& c = layer("Cast abutments");
        Mesh& b = layer("Bearings");
        float footing = site.bed - .5f, side = site.side, toe = site.toe, damp = site.bench, seat = -.36f;
        for (float e : ends) {
            auto span = [&](float x0, float x1, float y0, float y1, float z0, float z1, float drip) {
                pour(c, brick({std::min(e * x0, e * x1), y0, z0}, {std::max(e * x0, e * x1), y1, z1}), .15f, drip, damp, stone_cast, abutment);
            };
            span(toe, half + 1.1f, -side, side, footing, seat, seat);
            span(half + .1f, half + .52f, -side, side, seat - .04f, deckTop - .015f, deckTop);
            for (float s : ends) {
                Vec3 a{e * (toe + .02f), s * (side - .16f), 0}, d{e * .5f * site.wing, s * (site.wing + .1f), 0}, back = Vec3{e, -s * .5f, 0} * (.36f / 1.118f);
                std::array<Vec3, 8> k;
                for (int i = 0; i < 8; ++i) {
                    float far = i & 1 ? 1.12f : 0;
                    k[i] = a + d * far + (i & 2 ? back : Vec3{}) + Z * (i & 4 ? lerpf(.36f, .12f, far) : lerpf(footing, -1.2f, far));
                }
                pour(c, k, .15f, .36f, damp + .2f, stone_cast, abutment);
                span(half - .02f, half + .56f, std::min(s * (side - .3f), s * side), std::max(s * (side - .3f), s * side), seat - .1f, .42f, .42f);
                Vec3 p{e * half, s * plane, seat};
                box(b, at(p + Z * .045f), {.3f, .26f, .09f}, rubber, abutment, .01f);
                box(b, at(p + Z * .135f), {.34f, .28f, .09f}, corten, abutment);
                for (float o : ends) place(bolt, at(p + Vec3{o * .13f, -s * .1f, .18f}), Vec3(.8f));
            }
            // Checker plate bridges the movement gap.
            box(b, at({e * (half + .08f), 0, deckTop + .006f}), {.36f, width - .1f, .01f}, zinc, floor, .002f);
        }
    }

    float bend(float x) const { return .035f * std::pow(std::max(0.f, std::abs(x) - half - 7), 1.6f) * (x > 0 ? 1.f : -1.f); }
    void approach() {
        Mesh& m = layer("Broomed path");
        for (float e : ends) {
            constexpr float slab = 2.4f;
            for (int k = 0; k < 19; ++k) {
                Rng r(seed.child("bay", k + (e > 0 ? 40 : 0)));
                float a = half + .53f + slab * k, b = a + slab - .012f, tip = r.range(-.008f, .008f), shade = r.range(.86f, 1.1f);
                for (int face = 0; face < 3; ++face) {
                    Mesh p = patch(12, face ? 1 : 18, brushed, path, [&](float u, float v) {
                        float x = lerpf(a, b, e > 0 ? u : 1 - u), t = 2 * v - 1;
                        float y = face ? (face == 1 ? 1.f : -1.f) * (1.55f + .02f * (face == 1 ? 1 - v : v)) : t * 1.55f;
                        float z = deckTop - .012f * std::min(float(k), 8.f) + tip * (u - .5f) - .004f * y * y;
                        if (face) z -= .22f * (face == 1 ? 1 - v : v) * 1.f;
                        return Vec3{e * x, y + bend(e * x), z};
                    });
                    for (size_t i = 0; i < p.positions.size(); ++i) {
                        Vec3 q = p.positions[i];
                        float edge = smoothstep(1.2f, 1.55f, std::abs(q.y - bend(q.x)));
                        float n = fbm(q * .8f + drift, 4), broom = gradient_noise(q * Vec3{55, 1.5f, 1});
                        Vec3 c = Vec3{.245f, .232f, .202f} * (shade * (1 + .45f * n + .08f * broom - .28f * edge * (.5f + wear)));
                        p.vertex_albedo.push_back({c, 1.12f * luminance(c)});
                    }
                    geom_ops::append_mesh(m, p);
                }
            }
        }
        Mesh& posts = layer("Entry bollards");
        for (float e : ends)
            for (int k = -1; k <= 1; ++k) {
                float x = e * (half + 2.3f), lean = .03f * tone("lean", k + 5 + int(e), 1);
                Mat4 f = at({x, 1.05f * k, .1f}) * Mat4::rotation_x(lean);
                auto turn = [&](float r0, float r1, float z, float h, MaterialId mat) { geom_ops::append_mesh(posts, geom_ops::make_cylinder(r0, r1, h, 24, 1, mat, bollard), f * at({0, 0, z})); };
                turn(.062f, .062f, -.4f, 1.27f, film);
                turn(.062f, .04f, .87f, .035f, film);
                turn(.04f, .0f, .905f, .012f, film);
                turn(.0635f, .0635f, .68f, .075f, band);
                turn(.11f, .105f, .07f, .022f, film);
            }
    }

    void build() {
        frames();
        planking();
        guards();
        abutments();
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.min.z = std::max(out.bounds.min.z, site.bed);
        approach();
        excavate();
        corridor();
        auto& h = out.terrain_hint;
        h.preferred_target_z = .9f;
        h.preferred_camera_dist = 26;
        MaterialId granite = finish(B::SierraGranite, "park_boulder", {.2f, .19f, .172f}, .25f, .78f, {.085f, .085f, .055f});
        MaterialId needle = finish(B::PonderosaNeedleLive, "spruce_needle", {.03f, .05f, .024f}, .43f, .46f, {.1f, .06f, .025f});
        MaterialId leaf = finish(B::LiveGrass, "willow_leaf", {.05f, .092f, .03f}, .49f, .5f, {.12f, .08f, .03f});
        scatter(granite, needle, leaf, [&](float x, float y, float r) { return std::abs(x) > half - .1f && std::abs(y - bend(x)) < 1.62f + r; });
        out.estimated_mass_kg = 410. * 2 * half + 60. * 2 * half * width + 6.4e4;
        complete(site.bed);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "pedestrian_footbridge_truss";
    out.category = "structure.bridge";
    out.meshes.reserve(32);
    float half = .5f * clampf(params.get_float("length", 22), 15, 32), width = clampf(params.get_float("width", 3.2f), 2.2f, 4.2f) - .41f;
    Site site{};
    site.bed = -2.75f;
    site.stage = -2.3f;
    site.inner = 2.9f;
    site.run = half - 4.6f;
    site.straight = 6;
    site.sway = 5;
    site.toe = half - .42f;
    site.side = .5f * width + .85f;
    site.wing = 2.4f;
    site.bench = -1.45f;
    site.road = 2.1f;
    site.turf = {.066f, .084f, .031f};
    site.silt = {.07f, .056f, .04f};
    site.gravel = {.1f, .093f, .08f};
    site.boulders = 760;
    site.cobbles = 19000;
    site.tufts = 40000;
    site.scrub = 380;
    site.trees = 260;
    site.block = .72f;
    site.swell = .5f;
    site.tall = 12;
    Footbridge bridge{{{out, seed, env}, site}, half, width};
    bridge.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("pedestrian_footbridge_truss", "structure.bridge",
                    "Arched weathering-steel Pratt-truss footbridge with timber deck, mesh guards and entry bollards over a boulder creek", generate)
