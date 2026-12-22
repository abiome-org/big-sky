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

// Five by seven dot letters, one row per byte with the left column in bit 4.
struct Glyph {
    char code;
    std::array<uint8_t, 7> rows;
};
constexpr Glyph glyphs[] = {
    {'C', {14, 17, 16, 16, 16, 17, 14}}, {'L', {16, 16, 16, 16, 16, 16, 31}}, {'E', {31, 16, 16, 30, 16, 16, 31}},
    {'A', {14, 17, 17, 31, 17, 17, 17}}, {'R', {30, 17, 17, 30, 20, 18, 17}}, {'N', {17, 25, 21, 19, 17, 17, 17}},
    {'1', {4, 12, 4, 4, 4, 4, 14}},      {'5', {31, 16, 30, 1, 1, 17, 14}},   {'6', {6, 8, 16, 30, 17, 17, 14}},
    {'-', {0, 0, 0, 31, 0, 0, 0}},       {'\'', {4, 4, 8, 0, 0, 0, 0}},       {'"', {10, 10, 10, 0, 0, 0, 0}}};

struct TrussBridge : Creekside {
    float half, width;                         // Half span between bearings, overall deck width
    static constexpr int panels = 8;
    static constexpr float low = -.56f, high = 6.1f, top = .24f, seat = -1.22f;
    float bay = 2 * half / panels;
    float curb = .5f * width - .62f;           // Curb face
    float plane = .5f * width + .33f;          // Truss centreline
    float wall = half + .72f;                  // Road face of the backwall

    PartId asphalt = out.register_part("Asphalt wearing course", "road.surface");
    PartId chord = out.register_part("Chords and end posts", "bridge.truss");
    PartId web = out.register_part("Verticals and diagonals", "bridge.truss");
    PartId plates = out.register_part("Gusset plates", "bridge.connection");
    PartId rivets = out.register_part("Rivets and bolts", "hardware.fastener");
    PartId lateral = out.register_part("Portal, sway and lateral bracing", "bridge.bracing");
    PartId floor = out.register_part("Floor beams and stringers", "bridge.floor_system");
    PartId slab = out.register_part("Deck slab and curbs", "bridge.deck");
    PartId abutment = out.register_part("Abutments and wingwalls", "bridge.abutment");
    PartId bearing = out.register_part("Bearings and expansion joints", "bridge.bearing");
    PartId barrier = out.register_part("W-beam guardrail", "road.guardrail");
    PartId marking = out.register_part("Lane markings", "road.marking");
    PartId sign = out.register_part("Clearance and hazard signs", "road.sign");

    MaterialId green = coating("lead_green_paint", {.098f, .128f, .105f}, .155f, .56f);
    MaterialId chalk = coating("chalked_green_paint", {.142f, .166f, .142f}, .19f, .68f);
    MaterialId rust = finish(B::RustedSteel, "blistered_steel", {.135f, .062f, .031f}, .17f, .82f, {.075f, .036f, .02f});
    MaterialId stone_cast = cement("bridge_concrete");
    MaterialId bitumen = finish(B::AsphaltWeathered, "county_asphalt", {.069f, .067f, .063f}, .088f, .87f, {.1f, .092f, .078f});
    MaterialId yellow = finish(B::DefaultNeutral, "edge_paint", {.47f, .28f, .028f}, .52f, .6f, {.12f, .1f, .07f});
    MaterialId white = finish(B::DefaultNeutral, "road_paint", {.52f, .51f, .47f}, .55f, .6f, {.14f, .13f, .11f});
    MaterialId sheeting = finish(B::DefaultNeutral, "yellow_sheeting", {.6f, .36f, .022f}, .6f, .36f, {.2f, .15f, .08f});
    MaterialId ink = finish(B::DefaultNeutral, "black_legend", {.019f, .019f, .02f}, .03f, .45f, {.06f, .055f, .05f});
    MaterialId zinc = finish(B::GalvanizedSteel, "weathered_zinc", {.3f, .31f, .315f}, .24f, .5f, {.17f, .1f, .06f});
    MaterialId rubber = finish(B::DefaultNeutral, "joint_neoprene", {.03f, .03f, .031f}, .04f, .75f, {.06f, .055f, .05f});
    uint32_t rivet = 0, wide_lace = 0, slim_lace = 0;

    float tone(const char* tag, int i, float amount = .5f) const { return amount * (2 * Rng(seed.child(tag, i)).uniform() - 1); }
    // Paint on the more exposed pieces has chalked.
    MaterialId film(const char* tag, int i) const {
        return Rng(seed.child(tag, i)).chance(.42f) ? chalk : green;
    }

    // Scale breaks out in patches: around the joints, on ledges and in the salt splash of the deck.
    void corrode(Mesh& m, float level) const {
        Vec3 base[2];
        for (int k : {0, 1}) base[k] = out.custom_materials.get(k ? chalk : green).reflectance.to_linear_srgb();
        std::vector<MaterialId> from(m.positions.size(), green);
        for (size_t i = 0; i < m.indices.size(); ++i) from[m.indices[i]] = m.face_materials[i / 3];
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], q = p + drift;
            float node = std::abs(std::remainder(p.x + half, bay)), splash = std::exp(-1.1f * std::abs(p.z - top + .4f));
            float ledge = std::max(0.f, m.normals[i].z);
            float n = fbm(q * Vec3{1.5f, 1.5f, .8f}, 4) + .35f * gradient_noise(q * 5.5f);
            float bare = smoothstep(.2f, .62f, n * 1.5f + .3f * splash + .16f * ledge + .14f * (1 - smoothstep(.2f, .9f, node)) + .3f * (wear - .6f) + level);
            Vec3 paint = base[from[i] == chalk] * (1 + .5f * fbm(q * .7f, 3) + .12f * ledge);
            Vec3 scale = lerp(Vec3{.135f, .06f, .028f}, Vec3{.062f, .034f, .021f}, saturate(.5f + 1.5f * gradient_noise(q * 3.1f)));
            Vec3 c = lerp(paint, scale, .88f * bare);
            m.vertex_albedo.push_back({c, lerpf(1.32f * luminance(paint), .17f, bare)});
            m.attrs[i].wear = .25f * bare;
        }
    }

    void fasteners() {
        Mesh head = geom_ops::make_cylinder(.0185f, .015f, .009f, 8, 1, green, rivets);
        geom_ops::append_mesh(head, geom_ops::make_cylinder(.015f, .006f, .006f, 8, 1, green, rivets), at({0, 0, .009f}));
        rivet = stock("Button-head rivet", head);
        auto lace = [&](const char* name, float reach) {
            Mesh m;
            float angle = kPi / 4;
            Kit::box(m, yaw(angle), {reach / std::cos(angle) + .05f, .058f, .011f}, green, web, .002f);
            for (float s : ends) geom_ops::append_mesh(m, head, at({s * reach / 2, s * reach / 2, .0055f}));
            return stock(name, m);
        };
        wide_lace = lace("Chord lacing bar", .33f);
        slim_lace = lace("Post lacing bar", .25f);
    }
    void stud(Vec3 p, Vec3 n) {
        auto f = Basis::from_normal(n);
        uint32_t k = uint32_t(int(p.x * 97) * 131 + int(p.z * 113) + int(p.y * 61));
        float u = hash_float(k);
        place(rivet, Mat4::from_basis(f.tangent, f.bitangent, f.normal, p), Vec3(.75f + .4f * u), 0, hash_float(k + 9) < .1f + .22f * wear ? rust : 0);
    }

    // Two channels toed inwards. Lacing zigzags across the open faces, a cover plate may close the top.
    void built_up(Mesh& m, Vec3 a, Vec3 b, float across, float deep, uint32_t lace, bool cover, MaterialId mat, PartId part, float tint) {
        Vec3 dir = normalize(b - a), up = std::abs(dir.z) > .99f ? X : Z;
        Mat4 f = along((a + b) * .5f, dir, up);
        float l = length(b - a), step = lace == wide_lace ? .33f : .25f;
        for (float s : ends) {
            plate(m, f * at({0, s * across / 2, 0}), {l, .014f, deep}, mat, part, tint);
            for (float t : ends) plate(m, f * at({0, s * (across / 2 - .036f), t * (deep / 2 - .006f)}), {l, .072f, .012f}, mat, part, tint, .8f);
        }
        if (cover) {
            plate(m, f * at({0, 0, deep / 2 + .007f}), {l, across + .15f, .014f}, mat, part, tint + .1f);
            for (float s : ends)
                for (float x = -l / 2 + .1f; x < l / 2; x += .19f) stud(f.transform_point({x, s * (across / 2 + .035f), deep / 2 + .014f}), f.transform_vector(Z));
        }
        int n = int((l - 1.1f) / step);
        for (float t : ends) {
            if (cover && t > 0) continue;
            for (int i = 0; i < n; ++i)
                place(lace, f * at({(i + .5f - .5f * n) * step, 0, t * (deep / 2 + .006f)}) * Mat4::rotation_x(t > 0 ? 0 : kPi) * Mat4::scale({1, i % 2 ? 1.f : -1.f, 1}),
                      Vec3(.92f + .2f * hash_float(i * 7 + int(a.x * 13 + b.z * 5))), 0, mat);
            // Stay plates tie the channels at each end.
            for (float s : ends) box(m, f * at({s * (l / 2 - .33f), 0, t * (deep / 2 + .006f)}), {.42f, across + .03f, .012f}, mat, part, 0, tint);
        }
    }

    // Plate wrapped around the ends of its members and riveted along each of them.
    void gusset(Mesh& m, Vec3 p, const std::vector<std::pair<Vec3, float>>& arms, float across, float reach, MaterialId mat, float tint) {
        std::vector<Vec2> pts;
        for (auto [d, w] : arms)
            for (float s : ends) pts.push_back(Vec2{d.x, d.z} * reach + Vec2{-d.z, d.x} * (s * w));
        std::sort(pts.begin(), pts.end(), [](Vec2 a, Vec2 b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
        std::vector<Vec2> hull;
        auto turn = [](Vec2 o, Vec2 a, Vec2 b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); };
        for (int pass = 0; pass < 2; ++pass) {
            size_t base = hull.size();
            for (auto q : pts) {
                while (hull.size() >= base + 2 && turn(hull[hull.size() - 2], hull.back(), q) <= 1e-6f) hull.pop_back();
                hull.push_back(q);
            }
            hull.pop_back();
            std::reverse(pts.begin(), pts.end());
        }
        Mesh plate = prism(hull, .013f, mat, plates);
        for (float s : ends) {
            // The section lies in XZ, so its extrusion runs along -Y.
            Mat4 f = Mat4::from_basis(X, Z, -Y, p + Y * (s * across + (s > 0 ? .013f : 0)));
            geom_ops::append_mesh(m, plate, f, tint);
            for (auto [d, w] : arms)
                for (float r = .16f; r < reach - .03f; r += .1f)
                    for (float t : ends) stud(p + d * r + Vec3{-d.z, 0, d.x} * (t * (w - .045f)) + Y * (s * (across + .013f)), Y * s);
        }
    }

    Vec3 joint(int i, bool upper, float s) const { return {-half + bay * i, s * plane, upper ? high : low}; }

    void trusses() {
        for (float s : ends) {
            Mesh& c = layer("Riveted chords");
            Mesh& w = layer("Laced web members");
            Mesh& g = layer("Gusset plates");
            int key = s > 0 ? 100 : 0;
            for (int i = 0; i < panels; ++i) {
                built_up(c, joint(i, false, s), joint(i + 1, false, s), .33f, .38f, wide_lace, false, film("low", key + i), chord, tone("lowt", key + i));
                if (i > 0 && i + 1 < panels) built_up(c, joint(i, true, s), joint(i + 1, true, s), .33f, .38f, wide_lace, true, film("top", key + i), chord, tone("topt", key + i));
            }
            built_up(c, joint(0, false, s), joint(1, true, s), .33f, .38f, wide_lace, true, green, chord, tone("post", key));
            built_up(c, joint(panels, false, s), joint(panels - 1, true, s), .33f, .38f, wide_lace, true, chalk, chord, tone("post", key + 1));
            for (int i = 1; i < panels; ++i) built_up(w, joint(i, false, s) + Z * .16f, joint(i, true, s) - Z * .16f, .29f, .22f, slim_lace, false, film("vert", key + i), web, tone("vt", key + i));
            auto tie = [&](int from, int to, float deep, int k) {
                Vec3 a = joint(from, true, s), b = joint(to, false, s), d = normalize(b - a);
                a += d * .15f;
                b -= d * .15f;
                MaterialId mat = film("diag", key + k);
                Vec3 up = normalize(cross(d, Y));
                for (float t : ends) plate(w, along((a + b) * .5f + Y * (t * .135f), d, up), {length(b - a), .02f, deep}, mat, web, tone("dt", key + k));
                int n = int(length(b - a) / 1.25f);
                for (int j = 1; j < n; ++j) box(w, along(lerp(a, b, float(j) / n), d, up), {.24f, .29f, .012f}, mat, web, 0, .2f);
            };
            for (int i = 1; i < panels; ++i)
                if (2 * i != panels) tie(i, 2 * i < panels ? i + 1 : i - 1, i == 1 || i == panels - 1 ? .24f : .18f, i);
            tie(panels / 2, panels / 2 - 1, .1f, 20);
            tie(panels / 2, panels / 2 + 1, .1f, 21);
            for (int i = 0; i <= panels; ++i) {
                float e = i * 2 < panels ? 1.f : -1.f;
                bool end = i == 0 || i == panels;
                Vec3 slope = normalize(joint(1, true, 1) - joint(0, false, 1)), rake{slope.x * e, 0, slope.z}, fall = normalize(Vec3{-e * bay, 0, high - low});
                std::vector<std::pair<Vec3, float>> arms{{X * e, .17f}};
                if (end) arms.push_back({rake, .17f});
                else {
                    arms.push_back({-X * e, .17f});
                    arms.push_back({Z, .11f});
                    if (i != 1 && i != panels - 1) arms.push_back({fall, .13f});
                    if (2 * i == panels) arms.push_back({normalize(Vec3{bay, 0, high - low}), .13f});
                }
                gusset(g, joint(i, false, s), arms, .173f, end ? .62f : .58f, film("gl", key + i), tone("glt", key + i));
                if (end) continue;
                arms = {{X * e, .17f}, {-Z, .11f}, {normalize(Vec3{e * bay, 0, low - high}), .13f}};
                if (i == 1 || i == panels - 1) arms.push_back({-rake, .17f});
                else arms.push_back({-X * e, .17f});
                if (2 * i == panels) arms.push_back({normalize(Vec3{-bay, 0, low - high}), .13f});
                gusset(g, joint(i, true, s), arms, .173f, .56f, film("gu", key + i), tone("gut", key + i));
            }
            corrode(c, .02f);
            corrode(w, -.05f);
            corrode(g, .04f);
        }
    }

    void bracing() {
        Mesh& m = layer("Overhead bracing");
        float inner = plane - .17f;
        auto angle = [&](Vec3 a, Vec3 b, float leg, int k) {
            Vec3 d = normalize(b - a), side = normalize(cross(Z, d));
            MaterialId mat = film("angle", k);
            bar(m, a, b, leg, .011f, mat, lateral, tone("at", k));
            bar(m, a + side * (leg / 2 - .006f) - Z * (leg / 2), b + side * (leg / 2 - .006f) - Z * (leg / 2), .011f, leg, mat, lateral, tone("at", k));
        };
        for (int i = 1; i < panels; ++i) {
            float x = -half + bay * i;
            built_up(m, {x, -inner, high}, {x, inner, high}, .25f, .3f, slim_lace, false, film("strut", i), lateral, tone("st", i));
            if (i + 1 < panels) {
                float z = high + .22f;
                angle({x + .1f, -inner, z}, {x + bay - .1f, inner, z}, .1f, 10 * i);
                angle({x + .1f, inner, z - .03f}, {x + bay - .1f, -inner, z - .03f}, .1f, 10 * i + 1);
                box(m, at({x + bay / 2, 0, z - .012f}), {.42f, .42f, .01f}, chalk, lateral, .002f);
                for (int k = 0; k < 8; ++k) stud({x + bay / 2 + .13f * std::cos(k * kPi / 4), .13f * std::sin(k * kPi / 4), z + .004f}, Z);
            }
            if (i == 1 || i == panels - 1) continue;
            // Sway frame: a light lower strut hung on K webs, kneed into the posts.
            float z = high - .92f;
            angle({x, -inner, z}, {x, inner, z}, .11f, 10 * i + 2);
            for (float s : ends) {
                angle({x, 0, z}, {x, s * (inner - 1.9f), high - .16f}, .08f, 10 * i + 3 + (s > 0));
                angle({x, s * (inner - 1.9f), high - .16f}, {x, s * inner, z}, .08f, 10 * i + 5 + (s > 0));
                angle({x, s * (inner - 1.05f), z}, {x, s * inner, z - .95f}, .08f, 10 * i + 7 + (s > 0));
            }
        }
        // Portals lie in the plane of the end posts.
        Vec3 slope = joint(1, true, 0) - joint(0, false, 0);
        for (float e : ends) {
            auto point = [&](float y, float z) { return Vec3{e * (half - slope.x * (z - low) / slope.z), y, z}; };
            Vec3 normal = normalize(cross(Y, point(0, 1) - point(0, 0)));
            auto chordal = [&](Vec3 a, Vec3 b, float wide, int k) { bar(m, a, b, .1f, wide, film("portal", k), lateral, tone("pt", k), normalize(cross(normal, b - a))); };
            float lower = high - 1.02f;
            for (float o : ends) chordal(point(-inner, lower + .08f * o), point(inner, lower + .08f * o), .05f, 1);
            chordal(point(-inner, lower), point(inner, lower), .14f, 2);
            chordal(point(-inner, high - .2f), point(inner, high - .2f), .16f, 3);
            for (int k = 0; k < 6; ++k) {
                float y0 = lerpf(-inner, inner, k / 6.f), y1 = lerpf(-inner, inner, (k + 1) / 6.f);
                chordal(point(y0, k % 2 ? high - .2f : lower), point(y1, k % 2 ? lower : high - .2f), .085f, 4 + k);
                chordal(point(y1, lower), point(y1, high - .2f), .06f, 12 + k);
            }
            for (float s : ends) {
                chordal(point(s * (inner - 1.3f), lower), point(s * inner, lower - 1.25f), .13f, 20);
                Mesh web = prism({{0, 0}, {-.78f, 0}, {0, -.78f}}, .012f, green, lateral);
                Vec3 up = normalize(point(0, 1) - point(0, 0));
                geom_ops::append_mesh(m, web, Mat4::from_basis(Y * s, up, cross(Y * s, up), point(s * inner, lower)));
            }
            clearance(point(0, lower + .43f) + normal * (dot(normal, X * e) > 0 ? .2f : -.2f), e);
        }
        corrode(m, -.04f);
    }

    void legend(Mesh& m, const Mat4& f, const char* text, float height) {
        float dot = height / 7, x = 0;
        for (const char* c = text; *c; ++c) x += 6 * dot;
        x = -.5f * (x - dot);
        for (const char* c = text; *c; ++c, x += 6 * dot)
            for (auto& g : glyphs)
                if (g.code == *c)
                    for (int r = 0; r < 7; ++r)
                        for (int k = 0; k < 5; ++k)
                            if (g.rows[r] >> (4 - k) & 1)
                                geom_ops::append_mesh(m, patch(1, 1, ink, sign, [&](float u, float v) { return Vec3{x + (k + u) * dot, 0, height * .5f - (r + 1 - v) * dot}; }), f);
    }
    // Local X reads left to right and the face looks along -Y.
    void clearance(Vec3 p, float e) {
        Mesh& m = layer("Clearance sign");
        float tilt = .05f * env.wind_damage + .012f * wear;
        Mat4 f = at(p) * yaw(e * kHalfPi) * Mat4::rotation_y(tilt);
        box(m, f, {2.5f, .012f, .78f}, ink, sign, .003f);
        box(m, f * at({0, -.004f, 0}), {2.44f, .012f, .72f}, sheeting, sign, .002f);
        legend(m, f * at({0, -.0125f, .19f}), "CLEARANCE", .19f);
        legend(m, f * at({0, -.0125f, -.11f}), "15'-6\"", .3f);
        for (float s : ends) box(m, f * at({s * .9f, .045f, 0}), {.05f, .08f, .8f}, zinc, sign);
    }

    // Two per cent crown, carried through the approaches.
    static float crown(float y) { return top - .02f * std::abs(y); }

    void deck() {
        Mesh& steel = layer("Floor system");
        float under = top - .3f;
        for (int i = 0; i <= panels; ++i) {
            float x = -half + bay * i;
            girder(steel, {x, -plane + .17f, under - .42f}, {x, plane - .17f, under - .42f}, .3f, .84f, .014f, .024f, film("fb", i), floor, tone("fbt", i));
            for (float s : ends) {
                box(steel, at({x, s * (plane - .24f), under - .42f}), {.18f, .13f, .78f}, green, floor);
                for (int k = 0; k < 6; ++k)
                    for (float o : ends) stud({x + o * .06f, s * (plane - .305f), under - .75f + .13f * k}, Y * -s);
            }
        }
        for (int k = 0; k < 6; ++k) {
            float y = lerpf(-curb + .1f, curb - .1f, k / 5.f);
            girder(steel, {-half, y, under - .22f}, {half, y, under - .22f}, .19f, .44f, .011f, .018f, film("str", k), floor, tone("strt", k));
        }
        for (int i = 0; i < panels; ++i) {
            float x = -half + bay * i;
            for (float s : ends) bar(steel, {x, -s * (plane - .2f), low - .24f}, {x + bay, s * (plane - .2f), low - .24f - .03f * s}, .09f, .012f, film("bl", 2 * i + (s > 0)), lateral);
        }
        Mesh& c = layer("Deck slab");
        float edge = .5f * width;
        pour(c, brick({-half - .28f, -edge, under}, {half + .28f, edge, under + .2f}), .32f, top, -20, stone_cast, slab, .015f, {.215f, .2f, .168f});
        for (float s : ends) {
            float a = s * curb, b = s * edge;
            pour(c, brick({-half - .28f, std::min(a, b), under + .17f}, {half + .28f, std::max(a, b), top + .2f}), .16f, top + .2f, -20, stone_cast, slab, .03f, {.27f, .255f, .218f});
            for (int k = 0; k < 14; ++k) {
                // Scupper pipes discharge clear of the bottom chord.
                float x = lerpf(-half + 1.6f, half - 1.6f, k / 13.f);
                rod(steel, {x, s * (curb + .16f), under + .05f}, {x, s * (curb + .16f), under - .34f}, .05f, rust, floor);
            }
        }
    }

    void roadway() {
        Mesh& road = layer("Asphalt");
        auto pave = [&](float x0, float x1, float edge, int nx) {
            Mesh m = patch(nx, 44, bitumen, asphalt, [&](float u, float v) {
                float x = lerpf(x0, x1, u), y = lerpf(-edge, edge, v), rut = std::abs(std::abs(std::abs(y) - 1.85f) - .85f);
                float out = std::abs(x) > wall ? smoothstep(edge - .35f, edge, std::abs(y) + .24f * gradient_noise({x * 1.3f, y, drift.x})) : 0;
                return Vec3{x, y, crown(y) - .007f * (1 - smoothstep(.1f, .45f, rut)) + .006f * fbm(Vec3{x * .7f, y, 0} + drift, 3) - .17f * out};
            });
            for (size_t i = 0; i < m.positions.size(); ++i) {
                Vec3 p = m.positions[i];
                m.uvs[i] = {p.y / edge, 1};
                m.attrs[i].color_jitter = clampf(1.1f * fbm(p * .5f + drift, 4), -1, 1);
                m.attrs[i].wear = .25f * smoothstep(3.6f, 4.3f, std::abs(p.y));
            }
            geom_ops::append_mesh(road, m);
        };
        pave(-half - .24f, half + .24f, curb + .02f, 150);
        for (float s : ends) pave(std::min(s * (wall - .28f), s * 63), std::max(s * (wall - .28f), s * 63), 4.55f, 170);
        Mesh& paint = layer("Lane markings");
        auto stripe = [&](float y, float w, MaterialId mat) {
            for (auto [x0, x1] : {std::pair{-half - .22f, half + .22f}, {wall - .2f, 63.f}, {-63.f, -wall + .2f}})
                geom_ops::append_mesh(paint, patch(120, 1, mat, marking, [&](float u, float v) {
                    float x = lerpf(x0, x1, u), yy = y + (v - .5f) * w + .008f * gradient_noise({x * .8f, y, 1});
                    return Vec3{x, yy, crown(yy) + .0095f + .006f * fbm(Vec3{x * .7f, yy, 0} + drift, 3)};
                }));
        };
        for (float s : ends) {
            stripe(s * .11f, .105f, yellow);
            stripe(s * 3.62f, .12f, white);
        }
        // Compression seal between armoured edges at each backwall.
        Mesh& j = layer("Expansion joints");
        for (float e : ends) {
            box(j, at({e * (half + .36f), 0, top - .12f}), {.17f, 2 * curb, .1f}, rubber, bearing, .01f);
            for (float o : ends)
                for (float s : ends) bar(j, {e * (half + .36f) + o * .1f, 0, top - .035f}, {e * (half + .36f) + o * .1f, s * curb, crown(curb) - .035f}, .045f, .1f, zinc, bearing, 0, Z, .004f);
        }
    }

    // Folded W section on steel posts, bent down and away at the free ends.
    void guardrail() {
        constexpr Vec2 folds[] = {{.02f, -.156f}, {0, -.155f}, {-.079f, -.101f}, {-.084f, -.071f}, {-.004f, -.014f}, {-.004f, .014f},
                                  {-.084f, .071f}, {-.079f, .101f}, {0, .155f}, {.02f, .156f}};
        Mesh& rail = layer("W-beam rail");
        Mesh& posts = layer("Rail posts");
        rail.double_sided = true;
        float reach = half + 15.2f;
        auto line = [&](float x, float s) {
            float d = std::max(0.f, std::abs(x) - half - 7), dip = smoothstep(half + 11.4f, reach, std::abs(x));
            return Vec3{x, s * (curb + .02f + .007f * d * d), top + .66f - .85f * dip};
        };
        for (float s : ends) {
            for (size_t k = 1; k < std::size(folds); ++k) {
                Mesh m = patch(240, 1, zinc, barrier, [&](float u, float v) {
                    float x = reach * (2 * u - 1);
                    Vec2 f = v == 0 ? folds[k - 1] : folds[k];
                    return line(x, s) + Vec3{0, s * (f.x + .05f), f.y};
                });
                geom_ops::append_mesh(rail, m);
            }
            int n = int(2 * reach / 1.905f);
            for (int i = 0; i <= n; ++i) {
                float x = -reach + 1.4f + (2 * reach - 2.8f) * i / n;
                Vec3 p = line(x, s);
                if (std::abs(std::abs(x) - half - .4f) < .5f) continue;
                bool bridge = std::abs(x) < half + .4f;
                float base = bridge ? top + .19f : -.8f, lean = bridge ? 0 : .03f * tone("lean", i + (s > 0 ? 99 : 0), 1);
                Mat4 f = at({x, p.y + s * .2f, .5f * (base + p.z + .14f)}) * Mat4::rotation_x(lean);
                float tall = p.z + .14f - base;
                box(posts, f, {.007f, .13f, tall}, zinc, barrier, 0);
                for (float o : ends) box(posts, f * at({0, o * .065f, 0}), {.1f, .009f, tall}, zinc, barrier, 0);
                box(posts, at({x, p.y + s * .1f, p.z}), {.1f, .08f, .33f}, zinc, barrier, .004f);
                if (bridge) box(posts, at({x, p.y + s * .2f, base + .012f}), {.22f, .24f, .022f}, zinc, barrier, .003f);
                stud(p + Y * (s * .044f), Y * -s);
            }
        }
        // Striped object markers warn of the truss ends.
        Mesh& m = layer("Object markers");
        for (float e : ends)
            for (float s : ends) {
                Mat4 f = at({e * (half + 1.35f), s * (curb + .55f), 1.45f}) * yaw(e * kHalfPi) * Mat4::rotation_y(.03f * tone("marker", int(e + 2 * s), 1));
                box(m, f * at({0, .03f, -.75f}), {.05f, .04f, 2.4f}, zinc, sign);
                box(m, f, {.31f, .006f, .92f}, sheeting, sign, .001f);
                float dir = s * e;
                for (int k = 0; k < 4; ++k) {
                    float z = -.4f + .23f * k;
                    geom_ops::append_mesh(m, patch(1, 1, ink, sign, [&](float u, float v) {
                        float x = (u - .5f) * .3f;
                        return Vec3{x, -.0042f, clampf(z + .1f * v + dir * x * .75f, -.455f, .455f)};
                    }), f);
                }
            }
    }

    void abutments() {
        Mesh& c = layer("Cast abutments");
        Mesh& s_ = layer("Rocker bearings");
        float footing = site.bed - .9f, side = site.side, toe = site.toe, damp = site.bench;
        for (float e : ends) {
            auto span = [&](float x0, float x1, float y0, float y1, float z0, float z1, float cell, float drip) {
                pour(c, brick({std::min(e * x0, e * x1), y0, z0}, {std::max(e * x0, e * x1), y1, z1}), cell, drip, damp, stone_cast, abutment);
            };
            span(toe, wall + .5f, -side, side, footing, seat, .24f, seat);
            span(half + .52f, wall + .5f, -side, side, seat - .05f, top - .24f, .3f, top);
            // Bearing cap projects over the breast wall and throws a shadow line.
            span(toe - .09f, half + .5f, -side - .03f, side + .03f, seat - .36f, seat + .012f, .24f, seat);
            for (float s : ends) {
                span(toe - .02f, wall + .5f, std::min(s * (side - .42f), s * side), std::max(s * (side - .42f), s * side), seat - .1f, .52f, .22f, .52f);
                // Wing splays back into the bank.
                Vec3 a{e * (toe + .02f), s * (side - .1f), 0}, d{e * .5f * site.wing, s * (site.wing + .1f), 0}, back = Vec3{e, -s * .5f, 0} * (.52f / 1.118f);
                std::array<Vec3, 8> k;
                for (int i = 0; i < 8; ++i) {
                    float far = i & 1 ? 1.12f : 0;
                    k[i] = a + d * far + (i & 2 ? back : Vec3{}) + Z * (i & 4 ? lerpf(.5f, .14f, far) : lerpf(footing, -1.6f, far));
                }
                pour(c, k, .2f, .5f, damp + .4f, stone_cast, abutment);
                // Pedestal, masonry plate, rocker and pin under each end post.
                Vec3 p{e * half, s * plane, seat};
                pour(c, brick(p - Vec3{.42f, .4f, .03f}, p + Vec3{.42f, .4f, .16f}), .12f, seat + .1f, -20, stone_cast, abutment, .015f);
                box(s_, at(p + Z * .18f), {.62f, .5f, .045f}, rust, bearing);
                for (int r = -2; r <= 2; ++r) rod(s_, p + Vec3{r * .105f, -.21f, .245f}, p + Vec3{r * .105f, .21f, .245f}, .045f, rust, bearing, 14);
                box(s_, at(p + Z * .315f), {.54f, .46f, .045f}, green, bearing);
                box(s_, at(p + Z * .4f), {.34f, .4f, .14f}, green, bearing);
                rod(s_, {p.x, p.y - .27f, low}, {p.x, p.y + .27f, low}, .06f, rust, bearing, 16);
            }
            for (int k = 0; k < 4; ++k) {
                float y = lerpf(-side + 1.3f, side - 1.3f, k / 3.f);
                rod(s_, {e * (toe - .012f), y, damp + .32f}, {e * (toe + .2f), y, damp + .36f}, .055f, rubber, abutment, 14);
            }
        }
    }

    void build() {
        fasteners();
        trusses();
        bracing();
        deck();
        abutments();
        out.bounds = geom_ops::compute_asset_bounds(out);
        roadway();
        guardrail();
        excavate();
        corridor();
        auto& h = out.terrain_hint;
        h.preferred_target_z = 1.6f;
        h.preferred_camera_dist = 40;
        MaterialId granite = finish(B::SierraGranite, "creek_granite", {.205f, .195f, .178f}, .25f, .78f, {.085f, .085f, .055f});
        MaterialId needle = finish(B::PonderosaNeedleLive, "fir_needle", {.034f, .052f, .023f}, .43f, .46f, {.1f, .06f, .025f});
        MaterialId leaf = finish(B::LiveGrass, "alder_leaf", {.046f, .085f, .027f}, .48f, .5f, {.12f, .08f, .03f});
        scatter(granite, needle, leaf, [&](float x, float y, float r) {
            // Nothing sits on the pavement or against the rail posts.
            return std::abs(x) > half - .2f && std::abs(y) < curb + .4f + r;
        });
        out.estimated_mass_kg = 5200. * 2 * half + 480. * 2 * half * width + 6.2e5;
        complete(site.bed);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "steel_truss_highway_bridge";
    out.category = "structure.bridge";
    out.meshes.reserve(48);
    float half = .5f * clampf(params.get_float("length", 32), 24, 44), width = clampf(params.get_float("width", 9.5f), 8.6f, 12);
    Site site{};
    site.bed = -5;
    site.stage = -4.42f;
    site.inner = 4.6f;
    site.run = half - 7.2f;
    site.straight = 9;
    site.sway = 6;
    site.toe = half - .75f;
    site.side = .5f * width + 1.15f;
    site.wing = 5.2f;
    site.bench = -2.7f;
    site.road = 5.5f;
    site.turf = {.082f, .088f, .04f};
    site.silt = {.074f, .06f, .043f};
    site.gravel = {.1f, .094f, .082f};
    site.boulders = 1100;
    site.cobbles = 21000;
    site.tufts = 36000;
    site.scrub = 380;
    site.trees = 330;
    site.block = 1.15f;
    site.swell = .5f;
    site.tall = 15;
    TrussBridge bridge{{{out, seed, env}, site}, half, width};
    bridge.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("steel_truss_highway_bridge", "structure.bridge",
                    "Riveted Pratt through-truss highway bridge with laced members, portal bracing and cast abutments over a rocky creek", generate)
