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

struct Trestle : Creekside {
    float half;                                  // Half length between the bulkhead caps
    static constexpr float tieTop = .14f, tieDeep = .22f, stringer = .44f, cap = .36f, gauge = .7545f;
    static constexpr float capTop = tieTop - tieDeep - stringer, pileTop = capTop - cap;
    std::array<float, 3> bents{};

    PartId ballast = out.register_part("Ballast and roadbed", "rail.ballast");
    PartId pile = out.register_part("Creosoted pile bents", "bridge.pier");
    PartId capPart = out.register_part("Pile caps", "bridge.pier_cap");
    PartId brace = out.register_part("Sway and longitudinal braces", "bridge.bracing");
    PartId beam = out.register_part("Multi-ply stringers", "bridge.girder");
    PartId tie = out.register_part("Bridge ties", "rail.sleeper");
    PartId guard = out.register_part("Guard timbers and walkway", "bridge.deck");
    PartId railing = out.register_part("Safety railings", "bridge.handrail");
    PartId rail = out.register_part("Running rails", "rail.track");
    PartId iron = out.register_part("Bolts, washers and spikes", "hardware.fastener");
    PartId footing = out.register_part("Concrete footings", "bridge.foundation");
    PartId bulkhead = out.register_part("Timber bulkheads", "bridge.abutment");

    MaterialId wood = adjust(finish(B::LimeMortar, "creosoted_fir", {.1f, .075f, .053f}, .19f, .82f, {.088f, .075f, .058f}), [](PhysicalMaterial& m) {
        m.bump_scale = 60;
        m.bump_strength = .16f;
        m.density_kg_m3 = 760;
        m.combustibility = .72f;
        m.moisture_darkening = .5f;
    });
    MaterialId rusty = finish(B::RustedSteel, "corroded_iron", {.05f, .03f, .022f}, .1f, .8f, {.05f, .029f, .019f});
    MaterialId polished = finish(B::GalvanizedSteel, "running_surface", {.34f, .32f, .3f}, .3f, .3f, {.2f, .11f, .06f});
    MaterialId stone_cast = cement("footing_concrete");
    MaterialId crushed = finish(B::GravelRoad, "slag_ballast", {.118f, .11f, .1f}, .15f, .92f, {.08f, .068f, .05f});
    uint32_t bolt = 0, spike = 0, plateId = 0;
    std::array<uint32_t, 6> ties{};
    uint32_t long_tie = 0;

    // Grain follows local X. Old tar stays in the sheltered faces, sun silvers the upper ones.
    Vec4 stain(Vec3 p, float around, Vec3 n, Vec3 shift, float silver, float shade) const {
        Vec3 q{p.x, around, 0};
        q += shift;
        float line = gradient_noise(q * Vec3{.9f, 31, 1}) + .55f * gradient_noise(q * Vec3{2.1f, 74, 1});
        float check = smoothstep(.09f, .0f, std::abs(gradient_noise(q * Vec3{.55f, 13, 1} + Vec3{3, 9, 2}))) * smoothstep(-.1f, .25f, gradient_noise(q * Vec3{.8f, 3, 1}));
        float bleach = saturate(silver * (.55f + .75f * wear) * (.35f + .65f * std::max(0.f, n.z)) + .35f * gradient_noise(q * Vec3{.7f, 4, 1}));
        Vec3 c = lerp(Vec3{.058f, .041f, .029f}, Vec3{.2f, .177f, .146f}, bleach) * (shade * (1 + .55f * line) * (1 - .6f * check));
        return {vmax(c, Vec3(.012f)), lerpf(1.6f, 1.75f, bleach) * luminance(c)};
    }

    // Sawn stick centred on the origin with eased, slightly waney edges and end grain.
    Mesh stick(Seed key, Vec3 size, PartId part, float silver, float shade, float step = .24f) const {
        Rng r(key);
        Vec3 shift = r.unit_sphere() * 43;
        float ease = std::min({.012f, .2f * size.y, .2f * size.z}), bow = r.range(-.0015f, .0015f) * size.x;
        std::vector<Vec2> loop;
        Vec2 h{size.y * .5f, size.z * .5f};
        const Vec2 corner[] = {{h.x, -h.y}, {h.x, h.y}, {-h.x, h.y}, {-h.x, -h.y}};
        for (int k = 0; k < 4; ++k) {
            Vec2 a = corner[k], b = corner[(k + 1) % 4], d = (b - a) / length(b - a);
            for (float t : {0.f, .33f, .67f, 1.f}) loop.push_back(lerp2(a + d * ease, b - d * ease, t));
        }
        int sides = loop.size(), n = std::max(2, int(size.x / step));
        std::vector<float> run(sides + 1);
        for (int k = 0; k < sides; ++k) run[k + 1] = run[k] + length(loop[(k + 1) % sides] - loop[k]);
        Mesh m = patch(sides, n, wood, part, [&](float u, float v) {
            int k = int(std::lround(u * sides));
            float x = (v - .5f) * size.x;
            Vec2 c = loop[k % sides];
            float wane = .0045f * fbm(Vec3{x * 1.4f, c.x * 9, c.y * 9} + shift, 3) / std::max(.05f, std::max(h.x, h.y));
            return Vec3{x, c.x * (1 + wane), c.y * (1 + wane) + bow * (1 - 4 * (v - .5f) * (v - .5f))};
        });
        // The section runs counterclockwise about +X.
        for (size_t i = 0; i < m.positions.size(); ++i)
            m.vertex_albedo.push_back(stain(m.positions[i], run[i % (sides + 1)], m.normals[i], shift, silver, shade));
        for (float s : ends) {
            Mesh e;
            e.default_material = wood;
            e.default_part = part;
            for (int ring = 0; ring < 4; ++ring)
                for (int k = 0; k < sides; ++k) {
                    Vec2 c = loop[k] * (1 - ring / 3.f);
                    e.positions.push_back({s * .5f * size.x, c.x, c.y});
                    float rings = std::sin(130 * length(c + Vec2{.03f * shift.y, .1f})), split = gradient_noise({std::atan2(c.y, c.x) * 2.5f, shift.x, 1});
                    Vec3 col = Vec3{.092f, .07f, .05f} * (shade * (1 + .2f * rings - .6f * std::max(0.f, split)));
                    e.vertex_albedo.push_back({vmax(col, Vec3(.012f)), 1.6f * luminance(col)});
                    if (ring == 3) continue;
                    uint32_t a = ring * sides + k, b = ring * sides + (k + 1) % sides, c1 = b + sides, d = a + sides;
                    if (s < 0) std::swap(b, d);
                    e.indices.insert(e.indices.end(), {a, b, c1, a, c1, d});
                }
            geom_ops::append_mesh(m, e);
        }
        return m;
    }
    static Vec2 lerp2(Vec2 a, Vec2 b, float t) { return a + (b - a) * t; }
    void lay(Mesh& m, const char* tag, int i, Vec3 a, Vec3 b, float wide, float deep, PartId part, float silver, Vec3 up = Z) {
        Seed key = seed.child(tag, i);
        Rng r(key);
        float shade = r.range(.72f, 1.25f), tint = r.range(-.4f, .4f);
        geom_ops::append_mesh(m, stick(key, {length(b - a), wide, deep}, part, silver, shade), along((a + b) * .5f, b - a, up), tint);
    }
    void washer(Vec3 p, Vec3 n) {
        auto f = Basis::from_normal(n);
        place(bolt, Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::rotation_z(p.x * 7 + p.z * 5));
    }

    void hardware() {
        Mesh b = geom_ops::make_cylinder(.046f, .032f, .016f, 14, 1, rusty, iron);
        geom_ops::append_mesh(b, geom_ops::make_cylinder(.019f, .018f, .018f, 6, 1, rusty, iron), at({0, 0, .016f}));
        geom_ops::append_mesh(b, geom_ops::make_cylinder(.0095f, .009f, .045f, 8, 1, rusty, iron), at({0, 0, .016f}));
        bolt = stock("Drift bolt and ogee washer", b);
        Mesh s = geom_ops::make_beveled_box({.017f, .013f, .012f}, .004f, rusty, iron);
        spike = stock("Track spike", s);
        Mesh p;
        box(p, at({0, 0, .008f}), {.19f, .29f, .016f}, rusty, rail, .003f);
        for (float e : ends) box(p, at({0, e * .074f, .02f}), {.19f, .014f, .014f}, rusty, rail, .003f);
        plateId = stock("Tie plate", p);
        for (int i = 0; i < 6; ++i) ties[i] = stock("Bridge tie", stick(seed.child("tie", i), {2.95f, .215f, tieDeep}, tie, .85f, .8f + .09f * i), 2);
        long_tie = stock("Outrigger tie", stick(seed.child("outrigger"), {4.15f, .215f, tieDeep}, tie, .8f, 1), 2);
    }

    // Tapered round pile between two points, dark with tar and checked along the grain.
    void round(Mesh& m, int i, Vec3 a, Vec3 b, float r0, float r1, float water) {
        Seed key = seed.child("pile", i);
        Rng r(key);
        Vec3 shift = r.unit_sphere() * 31, axis = normalize(b - a);
        float l = length(b - a), shade = r.range(.75f, 1.2f), sweep = r.range(-.035f, .035f), turn = r.uniform() * 6;
        auto f = Basis::from_normal(axis);
        Mesh p = patch(18, std::max(8, int(l / .2f)), wood, pile, [&](float u, float v) {
            float t = u == 1 ? 0 : u * kTwoPi;
            Vec3 q{std::cos(t) * 1.3f, std::sin(t) * 1.3f, v * l * .8f};
            float rad = lerpf(r0, r1, v) * (1 + .06f * fbm(q + shift, 3));
            return a + axis * (v * l) + f.to_world({rad * std::cos(t), rad * std::sin(t), 0}) + f.tangent * (sweep * std::sin(kPi * v) * std::cos(turn));
        });
        for (size_t k = 0; k < p.positions.size(); ++k) {
            Vec3 q = p.positions[k];
            float u = p.uvs[k].x, around = std::sin(u * kTwoPi) * .3f + (u < .5f ? 0.f : 3.f);
            Vec4 c = stain({dot(q - a, axis), 0, 0}, around, {0, 0, .15f + .2f * p.normals[k].y}, shift, .75f, shade);
            // Algae and silt above the footing.
            float damp = 1 - smoothstep(0, .9f, q.z - water + .3f * fbm(q * 2 + drift, 3));
            p.vertex_albedo.push_back({lerp(c.xyz(), Vec3{.042f, .045f, .026f}, .7f * damp), lerpf(c.w, .12f, .6f * damp)});
        }
        geom_ops::append_mesh(m, p);
    }

    void substructure() {
        Mesh& piles = layer("Pile bents");
        Mesh& caps = layer("Pile caps");
        Mesh& sway = layer("Sway braces");
        Mesh& strap = layer("Cap straps");
        Mesh& feet = layer("Bent footings");
        constexpr float heads[] = {-1.55f, -gauge, 0, gauge, 1.55f};
        std::array<float, 3> sole{};
        for (int i = 0; i < 3; ++i) {
            float x = bents[i], low = 0;
            for (float y : {-2.4f, -1.2f, 0.f, 1.2f, 2.4f}) low = std::min(low, ground(x, y));
            sole[i] = low + .34f;
            float base = sole[i], tall = pileTop - base, batter = tall / 6.5f;
            pour(feet, brick({x - .48f, -2.15f - batter, base - 1.5f}, {x + .48f, 2.15f + batter, base}), .14f, base, base - .25f, stone_cast, footing, .03f);
            for (int k = 0; k < 5; ++k) {
                float spread = std::abs(heads[k]) > 1 ? std::copysign(batter, heads[k]) : 0;
                round(piles, i * 5 + k, {x, heads[k] + spread, base - .06f}, {x, heads[k], pileTop + .02f}, .175f, .155f, base);
                for (float e : ends) {
                    box(strap, at({x + e * .184f, heads[k], pileTop + .02f}), {.012f, .075f, .42f}, rusty, iron, 0);
                    for (float z : {-.12f, .14f}) washer({x + e * .19f, heads[k], pileTop + z}, X * e);
                }
            }
            lay(caps, "cap", i, {x, -2.18f, capTop - cap / 2}, {x, 2.18f, capTop - cap / 2}, cap, cap, capPart, .7f);
            // X braces lap the two faces, with girts splitting the taller bents into storeys.
            int storeys = tall > 3.4f ? 2 : 1;
            auto edge = [&](float z) { return 1.55f + batter * (pileTop - z) / tall; };
            for (int s = 0; s < storeys; ++s) {
                float z0 = lerpf(base + .3f, pileTop - .2f, float(s) / storeys), z1 = lerpf(base + .3f, pileTop - .2f, float(s + 1) / storeys);
                for (float e : ends) {
                    Vec3 a{x + e * .215f, -e * (edge(z0) + .22f), z0 + .1f}, b{x + e * .215f, e * (edge(z1) + .22f), z1 - .12f};
                    lay(sway, "sway", i * 8 + s * 2 + (e > 0), a, b, .085f, .26f, brace, .75f, normalize(cross(X, b - a)));
                    for (int k = 0; k < 5; ++k) {
                        float t = (k + .32f) / 4.64f;
                        washer(lerp(a, b, t) + X * (e * .044f), X * e);
                    }
                    if (s) lay(sway, "girt", i * 2 + (e > 0), {x + e * .215f, -edge(z0) - .35f, z0 - .08f}, {x + e * .215f, edge(z0) + .35f, z0 - .08f}, .085f, .25f, brace, .7f);
                }
            }
        }
        // Longitudinal X braces tie neighbouring bents along each outer pile line.
        for (int i = 0; i < 2; ++i)
            for (float s : ends)
                for (int d : {0, 1}) {
                    auto anchor = [&](int bent, float t) {
                        float z = lerpf(sole[bent] + .5f, pileTop - .35f, t), batter = (pileTop - sole[bent]) / 6.5f;
                        return Vec3{bents[bent], s * (1.55f + batter * (pileTop - z) / (pileTop - sole[bent]) + (d ? .21f : .3f)), z};
                    };
                    Vec3 a = anchor(i, d ? .1f : 1), b = anchor(i + 1, d ? 1 : .1f), v = normalize(b - a) * .28f;
                    lay(sway, "long", i * 4 + (s > 0) * 2 + d, a - v, b + v, .08f, .24f, brace, .75f);
                    for (Vec3 p : {a, b}) washer(p + Y * (s * .042f), Y * s);
                }
    }

    void bulkheads() {
        Mesh& m = layer("Bulkhead lagging");
        int id = 0;
        for (float e : ends) {
            float x = e * (site.toe + .16f), low = site.bench - .7f;
            constexpr float course = .3f;
            int rows = int((capTop - cap - low) / course) + 1;
            for (int j = 0; j < rows; ++j) {
                float z = capTop - cap - (j + .5f) * course, stagger = .06f * std::sin(j * 2.3f + e);
                lay(m, "lag", id++, {x, -site.side - .2f + stagger, z}, {x, site.side + .2f + stagger, z}, .3f, course - .012f, bulkhead, .55f);
            }
            for (int j = 0; j < 4; ++j) lay(m, "back", id++, {e * (site.toe + .62f), -site.side, capTop - .16f + .29f * j - .02f}, {e * (site.toe + .62f), site.side, capTop - .16f + .29f * j - .02f}, .2f, .28f, bulkhead, .6f);
            lay(m, "sill", id++, {x + e * .03f, -site.side - .25f, capTop - cap / 2}, {x + e * .03f, site.side + .25f, capTop - cap / 2}, cap, cap, capPart, .7f);
            for (float s : ends) {
                Vec3 corner{x, s * (site.side + .05f), 0}, dir = normalize(Vec3{e * .5f, s, 0});
                int courses = int((.2f - low) / course) + 1;
                for (int j = 0; j < courses; ++j) {
                    float z = .16f - (j + .5f) * course, reach = 1.12f * site.wing * std::min(1.f, .52f + .16f * j) + .1f * std::sin(j * 3.f + s);
                    lay(m, "wing", id++, corner + Z * z - dir * .12f, corner + dir * reach + Z * z, .27f, course - .012f, bulkhead, .6f);
                }
                for (float t : {.25f, 1.25f}) {
                    Vec3 p = corner + dir * t + Vec3{-e * .2f, 0, 0};
                    round(m, 60 + id++, p + Z * low, p + Z * (t < 1 ? .32f : .05f), .13f, .125f, low + .5f);
                }
            }
        }
    }

    void superstructure() {
        Mesh& m = layer("Stringer plies");
        int id = 0;
        std::vector<float> stops{-half - .1f, bents[0], bents[1], bents[2], half + .1f};
        for (float s : ends)
            for (int ply = -1; ply <= 1; ++ply) {
                // Plies run over two spans and break joint above alternate caps.
                std::vector<float> cuts = ply == 0 ? std::vector<float>{stops[0], stops[2], stops[4]} : std::vector<float>{stops[0], stops[1], stops[3], stops[4]};
                float y = s * gauge + ply * .212f, z = capTop + stringer / 2;
                for (size_t k = 1; k < cuts.size(); ++k) lay(m, "ply", id++, {cuts[k - 1] + .006f, y, z}, {cuts[k] - .006f, y, z}, .2f, stringer, beam, .6f);
                if (ply == int(s))
                    for (int k = 0; k < 16; ++k) washer({lerpf(-half + .4f, half - .4f, k / 15.f), y + s * .1f, z + (k % 2 ? .11f : -.11f)}, Y * s);
            }
        Mesh& g = layer("Guard timbers and walkways");
        Mesh& posts = layer("Safety railing");
        Mesh& wear_strip = layer("Guard timber straps");
        float reach = half + .55f;
        int count = int(2 * reach / .405f);
        for (int i = 0; i <= count; ++i) {
            Rng r(seed.child("spacing", i));
            float x = -reach + 2 * reach * i / count + r.range(-.012f, .012f), skew = r.range(-.012f, .012f), slip = r.range(-.03f, .03f), tone = r.range(.72f, 1.2f);
            int kind = r.range_int(0, 5);
            bool outrigger = i % 4 == 2;
            place(outrigger ? long_tie : ties[kind], at({x, slip, tieTop - tieDeep / 2}) * yaw(kHalfPi + skew), Vec3(tone));
            fasten(x);
            for (float s : ends) washer({x, s * 1.24f, tieTop + .165f}, Z);
            if (!outrigger) continue;
            for (float s : ends) {
                float lean = .025f * r.normal() + .06f * env.wind_damage * r.uniform();
                Mat4 f = at({x + .12f, s * 1.98f, tieTop - .2f}) * Mat4::rotation_x(lean);
                geom_ops::append_mesh(posts, stick(seed.child("post", i * 2 + (s > 0)), {1.36f, .1f, .1f}, railing, 1, tone), f * at(Z * .68f) * Mat4::rotation_y(-kHalfPi));
                for (float z : {.12f, .26f}) washer(f.transform_point({0, s * .05f, z}), Y * s);
            }
        }
        for (float s : ends) {
            for (int k = 0; k < 4; ++k) {
                float x0 = lerpf(-reach - .1f, reach + .1f, k / 4.f), x1 = lerpf(-reach - .1f, reach + .1f, (k + 1) / 4.f);
                lay(g, "guard", k + (s > 0 ? 10 : 0), {x0, s * 1.24f, tieTop + .083f}, {x1 - .006f, s * 1.24f, tieTop + .083f}, .17f, .165f, guard, .95f);
                // Steel wearing strap on the inner arris of the guard timber.
                bar(wear_strip, {x0, s * 1.158f, tieTop + .15f}, {x1 - .006f, s * 1.158f, tieTop + .15f}, .008f, .06f, rusty, guard, 0, Z, 0);
                for (float z : {1.1f, .62f}) lay(posts, "rail", k * 2 + (z > 1) + (s > 0 ? 10 : 0), {x0, s * 1.905f, tieTop + z}, {x1 - .004f, s * 1.905f, tieTop + z}, .045f, .145f, railing, 1);
                for (int j = 0; j < 2; ++j) lay(g, "walk", k * 2 + j + (s > 0 ? 10 : 0), {x0, s * (1.47f + .27f * j), tieTop + .026f}, {x1 - .01f, s * (1.47f + .27f * j), tieTop + .026f}, .25f, .048f, guard, 1);
            }
        }
    }
    // Plates and spikes seat both rails on one tie.
    void fasten(float x) {
        for (float s : ends) {
            place(plateId, at({x, s * gauge, tieTop}));
            for (float t : ends)
                for (float o : ends) place(spike, at({x + o * .055f, s * gauge + t * .088f, tieTop + .028f}));
        }
    }

    void track() {
        Mesh& steel = layer("Running rails");
        float base = tieTop + .016f, reach = 57;
        for (float s : ends) {
            for (float x = -reach; x < reach - .1f; x += 11.4f) {
                float x1 = x + 11.394f, y = s * gauge, mid = (x + x1) / 2, l = x1 - x;
                box(steel, at({mid, y, base + .009f}), {l, .127f, .017f}, rusty, rail, .004f);
                box(steel, at({mid, y, base + .06f}), {l, .015f, .09f}, rusty, rail, 0);
                box(steel, at({mid, y, base + .119f}), {l, .066f, .034f}, rusty, rail, .007f);
                box(steel, at({mid, y - s * .004f, base + .1362f}), {l, .042f, .0012f}, polished, rail, 0);
                for (float t : ends) box(steel, at({x, y + t * .021f, base + .058f}), {.61f, .02f, .07f}, rusty, rail, .004f);
                for (int k = 0; k < 4; ++k) place(bolt, at({x - .22f + .147f * k, y + s * .032f, base + .058f}) * Mat4::rotation_x(-s * kHalfPi) * Mat4::scale(.55f));
            }
        }
        for (float e : ends)
            for (int k = 0; k < 84; ++k) {
                Rng r(seed.child("sleeper", k + (e > 0 ? 100 : 0)));
                float x = e * (half + 1.05f + .56f * k + r.range(-.04f, .04f)), slip = r.range(-.07f, .07f), skew = r.range(-.03f, .03f), tone = r.range(.6f, 1.15f);
                place(ties[r.range_int(0, 5)], at({x, slip, tieTop - tieDeep / 2}) * yaw(kHalfPi + skew) * Mat4::scale({.86f, 1, 1}), Vec3(tone));
                fasten(x);
            }
        // Ballast shoulders fall away to the cess.
        Mesh& bed = layer("Ballast");
        auto level = [&](float x, float y) {
            float d = std::abs(y) + .22f * fbm(Vec3{x * .7f, y, 0} + drift, 3), crib = .022f * fbm(Vec3{x * 5, y * 5, 0} + drift, 3);
            return tieTop - .055f + crib - .27f * smoothstep(1.4f, 2.35f, d) - .05f * (1 - smoothstep(0, .4f, std::abs(y)));
        };
        for (float e : ends) {
            Mesh b = patch(300, 34, crushed, ballast, [&](float u, float v) {
                float x = e * (site.toe + .74f + 47.5f * (e > 0 ? u : 1 - u)), y = lerpf(-2.5f, 2.5f, v);
                return Vec3{x, y, level(x, y)};
            });
            for (size_t i = 0; i < b.positions.size(); ++i) {
                Vec3 p = b.positions[i];
                b.attrs[i].color_jitter = clampf(.9f * gradient_noise(p * 4.3f) + .8f * fbm(p * .5f + drift, 3) - .5f * (1 - smoothstep(.1f, .7f, std::abs(p.y))), -1, 1);
            }
            geom_ops::append_mesh(bed, b);
        }
        std::array<uint32_t, 4> stones;
        for (int i = 0; i < 4; ++i) stones[i] = clast(seed.child("ballast", i), crushed, ballast, 1);
        for (int i = 0; i < 11000; ++i) {
            Rng r(seed.child("clast", i));
            float u = r.uniform(), x = site.toe + .8f + 26 * u * u, y = r.range(-2.4f, 2.4f), size = r.range(.018f, .042f), spin = r.uniform() * 6, tip = r.range(-.6f, .6f), tone = r.range(.45f, 1.35f), flat = r.range(.55f, .95f);
            if (r.chance(.5f)) x = -x;
            place(stones[i % 4], at({x, y, level(x, y) + .3f * size}) * yaw(spin) * Mat4::rotation_x(tip) * Mat4::scale({size, size * flat, size * .75f}), Vec3{tone, tone * .98f, tone * .94f});
        }
    }

    void build() {
        bents = {-.505f * half, 0, .505f * half};
        hardware();
        substructure();
        bulkheads();
        superstructure();
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.min.z = site.bed;
        track();
        excavate();
        corridor();
        auto& h = out.terrain_hint;
        h.preferred_target_z = -1.4f;
        h.preferred_camera_dist = 22;
        MaterialId granite = finish(B::SierraGranite, "ravine_granite", {.185f, .172f, .152f}, .24f, .8f, {.075f, .078f, .046f});
        MaterialId needle = finish(B::PonderosaNeedleLive, "fir_needle", {.032f, .05f, .022f}, .43f, .46f, {.1f, .06f, .025f});
        MaterialId leaf = finish(B::LiveGrass, "vine_maple_leaf", {.046f, .084f, .025f}, .48f, .5f, {.13f, .08f, .03f});
        scatter(granite, needle, leaf, [&](float x, float y, float r) {
            // The low bank opposite the bents stays open to view.
            if (y > 9 && y < 21 && std::abs(x + .25f * y) < 3.6f && r < .15f) return true;
            for (float b : bents)
                if (std::abs(x - b) < .5f + r && std::abs(y) < 3 + r) return true;
            return std::abs(x) > half && std::abs(y) < 2.3f + r;
        });
        out.estimated_mass_kg = 1350. * 2 * half + 5.2e4;
        complete(site.bed);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "timber_trestle_bridge_bent";
    out.category = "structure.bridge";
    out.meshes.reserve(32);
    float half = .5f * clampf(params.get_float("length", 18), 14, 24), depth = clampf(params.get_float("depth", 6.4f), 4.5f, 8);
    Site site{};
    site.bed = -depth;
    site.stage = -depth + .5f;
    site.inner = 1.9f;
    site.run = half - 2.4f;
    site.straight = 7;
    site.sway = 5;
    site.toe = half - .16f;
    site.side = 2.45f;
    site.wing = 2.6f;
    site.bench = -1.75f;
    site.road = 2.7f;
    site.turf = {.078f, .07f, .038f};
    site.silt = {.07f, .054f, .037f};
    site.gravel = {.098f, .088f, .073f};
    site.boulders = 1500;
    site.cobbles = 21000;
    site.tufts = 30000;
    site.scrub = 420;
    site.trees = 520;
    site.block = .95f;
    site.swell = .16f;
    site.tall = 17;
    Trestle bridge{{{out, seed, env}, site}, half};
    bridge.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("timber_trestle_bridge_bent", "structure.bridge",
                    "Creosoted timber railroad trestle on three X-braced pile bents across a rocky ravine", generate)
