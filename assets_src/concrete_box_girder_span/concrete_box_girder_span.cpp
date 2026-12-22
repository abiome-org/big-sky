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

struct Overpass : Kit {
    float half, width;                          // Half length between expansion joints, overall deck width
    static constexpr float top = 6.75f, depth = 1.62f, fill = 6.5f, bent = 7.05f;
    float curb = .5f * width - .46f;            // Toe of the parapets

    PartId asphalt = out.register_part("Asphalt wearing course", "road.surface");
    PartId girder_ = out.register_part("Prestressed box girder", "bridge.girder");
    PartId pier = out.register_part("Hammerhead piers", "bridge.pier");
    PartId footing = out.register_part("Pier footings", "bridge.foundation");
    PartId parapet = out.register_part("Jersey parapets", "bridge.parapet");
    PartId joint = out.register_part("Expansion joints and bearings", "bridge.bearing");
    PartId abutment = out.register_part("Stub abutments and wingwalls", "bridge.abutment");
    PartId paving = out.register_part("Concrete slope paving", "bridge.slope_protection");
    PartId drain = out.register_part("Scuppers and downspouts", "bridge.drainage");
    PartId marking = out.register_part("Lane markings", "road.marking");
    PartId lamp = out.register_part("Roadway light pole", "utility.streetlight");
    PartId barrier = out.register_part("W-beam guardrail", "road.guardrail");
    PartId earth = out.register_part("Embankments", "terrain.embankment");
    PartId stone = out.register_part("Verge gravel", "terrain.rock");
    PartId grass = out.register_part("Verge grasses", "vegetation.grass");
    PartId brush = out.register_part("Embankment scrub", "vegetation.shrub");
    PartId woods = out.register_part("Conifers", "vegetation.tree");

    MaterialId concrete = cement("structural_concrete");
    MaterialId bitumen = finish(B::AsphaltWeathered, "overpass_asphalt", {.064f, .063f, .061f}, .084f, .87f, {.1f, .092f, .078f});
    MaterialId yellow = finish(B::DefaultNeutral, "edge_paint", {.47f, .28f, .028f}, .52f, .6f, {.12f, .1f, .07f});
    MaterialId white = finish(B::DefaultNeutral, "road_paint", {.52f, .51f, .47f}, .55f, .6f, {.14f, .13f, .11f});
    MaterialId zinc = finish(B::GalvanizedSteel, "weathered_zinc", {.3f, .31f, .315f}, .24f, .5f, {.17f, .12f, .08f});
    MaterialId rust = coating("joint_armour", {.075f, .07f, .064f}, .09f, .55f, {.07f, .042f, .028f});
    MaterialId rubber = finish(B::DefaultNeutral, "joint_neoprene", {.028f, .028f, .029f}, .035f, .75f, {.06f, .055f, .05f});
    MaterialId shade = mat_id(B::DarkInterior);
    MaterialId glass = finish(B::DefaultNeutral, "luminaire_lens", {.5f, .5f, .47f}, .45f, .2f, {.2f, .18f, .15f});
    uint32_t bolt = 0;

    static float crown(float y) { return top - .02f * std::abs(y); }
    static float lower(float x) { return .13f - .018f * std::abs(x); }

    // Fill rises on a rounded cone at each corner. The return walls hold the last metres behind the seats.
    float ground(float x, float y) const {
        Vec3 p{x, y, 0};
        float along = std::max(0.f, half + 2.3f - std::abs(x)) / 9.75f, across = std::max(0.f, std::abs(y) - .5f * width - .9f) / 12.5f;
        float r = std::hypot(along, across), z = fill * (1 - r);
        z = z > .5f ? z : .5f * std::exp(2 * z - 1); // Ease the toe into the verge
        z = std::min(z, fill - .35f * std::exp(-5 * r));
        float off = smoothstep(5.3f, 10, std::abs(x)) * saturate(across * 3);
        z += off * (.24f * fbm(p * .5f + drift, 4) + .05f * gradient_noise(p * 2.3f)) - .18f * smoothstep(7.4f, 5.6f, std::abs(x));
        if (std::abs(y) < .5f * width - .12f && std::abs(x) > half + .15f) z = fill;
        return z;
    }

    // One sheet of cast surface with its colour.
    template <class F> void sheet(Mesh& m, int nx, int ny, PartId part, float drip, float damp, F point, Vec3 base = {.255f, .24f, .205f}, float bay = 0) const {
        Mesh p = patch(nx, ny, concrete, part, point);
        for (size_t i = 0; i < p.positions.size(); ++i) {
            Vec3 q = p.positions[i];
            Vec4 c = cast(q, p.normals[i], drip, damp, base);
            if (bay > 0) {
                // Segments cast against each other differ slightly in cement and show a tight joint.
                float k = std::floor((q.x + half) / bay), d = std::abs(std::remainder(q.x + half, bay));
                c = c * ((.93f + .15f * hash_float(uint32_t(int(k) + 77))) * (1 - .3f * (1 - smoothstep(.02f, .09f, d))));
            }
            p.vertex_albedo.push_back(c);
        }
        geom_ops::append_mesh(m, p);
    }

    void superstructure() {
        Mesh& m = layer("Box girder");
        float edge = .5f * width, slab = .24f, haunch = .42f, web = .27f * width, sole = .215f * width, under = top - depth;
        // Half section from the fascia down to the centre of the soffit. Drip groove behind the edge.
        std::vector<Vec2> s{{edge, crown(edge) + .02f}, {edge, crown(edge) - slab}, {edge - .16f, crown(edge) - slab - .012f}, {edge - .19f, crown(edge) - slab + .012f},
                            {edge - .22f, crown(edge) - slab - .016f}, {web + .55f, crown(web) - haunch}, {web, crown(web) - haunch - .2f}, {sole + .05f, under + .05f}, {sole, under}, {0, under}};
        float l = half - .03f;
        for (float e : ends)
            for (size_t k = 1; k < s.size(); ++k) {
                Vec2 a = s[k - 1], b = s[k];
                int nv = std::max(1, int(length(b - a) / .3f));
                sheet(m, 170, nv, girder_, k < 3 ? top : crown(edge) - slab, -20, [&](float u, float v) {
                    float x = (2 * u - 1) * l * -e, t = v;
                    return Vec3{x, e * lerpf(a.x, b.x, t), lerpf(a.y, b.y, t)};
                }, {.262f, .248f, .214f}, 3);
            }
        for (float e : ends)
            sheet(m, 40, 5, girder_, top, -20, [&](float u, float v) {
                float y = (2 * u - 1) * edge * e, d = std::abs(y);
                float low = d > web ? lerpf(crown(web) - haunch - .2f, crown(edge) - slab, saturate((d - web) / (edge - web))) : d > sole ? lerpf(under, crown(web) - haunch - .2f, (d - sole) / (web - sole)) : under;
                return Vec3{e * l, y, lerpf(low, crown(y) - .02f, v)};
            });
        // Vents along the soffit and the anchorage blisters of the tendons.
        for (int k = 0; k < 9; ++k)
            for (float e : ends) geom_ops::append_mesh(layerHole(), geom_ops::make_cylinder(.05f, .05f, .012f, 14, 1, shade, girder_), at({-12.f + 3 * k, e * .62f * sole, under - .01f}));
        safetyShapes();
    }
    // Dark openings share one mesh.
    size_t holes = size_t(-1);
    Mesh& layerHole() {
        if (holes == size_t(-1)) {
            holes = out.meshes.size();
            layer("Drain and vent openings");
        }
        return out.meshes[holes];
    }

    // F-shape barrier with a radiused toe, open at the scuppers.
    void safetyShapes() {
        Mesh& m = layer("Jersey parapets");
        Mesh& pipes = layer("Downspouts");
        std::vector<Vec2> face{{0, 0}, {.0f, .075f}};
        for (int k = 1; k <= 8; ++k) {
            float t = k / 8.f, u = 1 - t;
            // Quadratic from the vertical toe into the steep upper face.
            face.push_back(Vec2{0, .075f} * (u * u) + Vec2{.15f, .25f} * (2 * u * t) + Vec2{.2f, .5f} * (t * t));
        }
        for (Vec2 p : {Vec2{.243f, 1.02f}, {.262f, 1.066f}, {.3f, 1.08f}, {.4f, 1.08f}, {.438f, 1.066f}, {.46f, 1.03f}, {.46f, -.06f}}) face.push_back(p);
        float reach = half + 3.3f;
        std::vector<std::array<float, 3>> runs;
        for (float x = -reach; x < reach - .01f; x += 3.f) {
            float x1 = std::min(reach, x + 3), mid = (x + x1) / 2;
            bool open = std::abs(mid) < half - 1 && int(std::round((mid + reach) / 3)) % 2 == 0;
            if (open) {
                runs.push_back({x + .009f, mid - .27f, 0});
                runs.push_back({mid - .27f, mid + .27f, .105f});
                runs.push_back({mid + .27f, x1 - .009f, 0});
            } else runs.push_back({x + .009f, x1 - .009f, 0});
        }
        for (float s : ends)
            for (auto [x0, x1, clear] : runs) {
                auto at_ = [&](float x, Vec2 p) { return Vec3{x, s * (curb + p.x), crown(curb) + .0f + std::max(p.y, clear)}; };
                for (size_t k = 1; k < face.size(); ++k) {
                    if (face[k].y <= clear && k + 1 < face.size()) continue;
                    int n = std::max(1, int((x1 - x0) / .16f)), nv = std::max(1, int(length(face[k] - face[k - 1]) / .22f));
                    sheet(m, n, nv, parapet, crown(curb) + 1.08f, crown(curb) - .55f, [&](float u, float v) {
                        return at_(lerpf(x0, x1, s > 0 ? 1 - u : u) , face[k - 1] + (face[k] - face[k - 1]) * (1 - v));
                    }, {.3f, .287f, .252f});
                }
                for (float e : ends) {
                    float x = e > 0 ? x1 : x0;
                    sheet(m, 1, 8, parapet, 8, -20, [&](float u, float v) {
                        float h = lerpf(clear, 1.075f, v), inner = 0;
                        for (size_t k = 1; k < 13; ++k)
                            if (h >= face[k - 1].y && h <= face[k].y && face[k].y > face[k - 1].y) inner = lerpf(face[k - 1].x, face[k].x, (h - face[k - 1].y) / (face[k].y - face[k - 1].y));
                        float t = s * e > 0 ? u : 1 - u;
                        return Vec3{x, s * (curb + lerpf(inner, .455f, 1 - t)), crown(curb) + h};
                    }, {.3f, .287f, .252f});
                }
                if (clear > 0) {
                    float x = (x0 + x1) / 2;
                    box(layerHole(), at({x, s * (curb + .23f), crown(curb) + .006f}), {.52f, .46f, .012f}, shade, drain, 0);
                    // Spout carries runoff clear of the fascia.
                    box(pipes, at({x, s * (.5f * width + .06f), crown(curb) - .02f}), {.34f, .16f, .1f}, zinc, drain, .006f);
                    rod(pipes, {x, s * (.5f * width + .085f), crown(curb) - .05f}, {x, s * (.5f * width + .085f), crown(curb) - .5f}, .055f, zinc, drain, 14);
                }
            }
    }

    // Lofted elongated octagon. The shaft flares into the hammerhead on an elliptical sweep.
    void piers() {
        Mesh& m = layer("Hammerhead piers");
        Mesh& pads = layer("Pot bearings");
        constexpr float head = 4.82f, spring = 2.45f, foot = -.35f;
        for (float e : ends) {
            float x = e * bent;
            auto profile = [&](float z) {
                float t = saturate((z - spring) / (4.28f - spring)), flare = 1 - std::sqrt(std::max(0.f, 1 - t * t));
                return Vec2{.68f + .07f * flare, 1.18f + 1.62f * flare}; // Half extents along X and Y
            };
            auto ring = [&](int k, float z) {
                Vec2 h = profile(z);
                float c = .3f;
                const Vec2 p[] = {{h.x, -h.y + c}, {h.x, h.y - c}, {h.x - c, h.y}, {-h.x + c, h.y}, {-h.x, h.y - c}, {-h.x, -h.y + c}, {-h.x + c, -h.y}, {h.x - c, -h.y}};
                return p[k % 8];
            };
            for (int k = 0; k < 8; ++k) {
                bool broad = k % 4 == 0;
                sheet(m, broad ? 34 : 6, 48, pier, head, .1f, [&](float u, float v) {
                    float z = lerpf(foot, head, v);
                    Vec2 a = ring(k, z), b = ring(k + 1, z), p = a + (b - a) * u;
                    float inset = 0;
                    if (broad) {
                        // Three vertical reveals formed into the broad faces.
                        float y = std::abs(p.y), d = std::min(y, std::abs(y - .46f));
                        inset = .055f * (1 - smoothstep(.055f, .095f, d)) * smoothstep(.55f, .75f, z) * (1 - smoothstep(4.15f, 4.3f, z));
                    }
                    return Vec3{x + p.x - (k == 0 ? inset : k == 4 ? -inset : 0), p.y, z};
                }, {.262f, .246f, .21f});
            }
            sheet(m, 6, 16, pier, 9, -20, [&](float u, float v) {
                Vec2 h = profile(head);
                return Vec3{x + (2 * u - 1) * h.x * (std::abs(2 * v - 1) > .98f ? .6f : 1), (2 * v - 1) * h.y, head};
            });
            pour(m, brick({x - 1.35f, -2.05f, -1.1f}, {x + 1.35f, 2.05f, .17f}), .2f, .17f, -.1f, concrete, footing, .05f);
            for (float s : ends) {
                Vec3 p{x, s * 1.9f, head};
                box(pads, at(p + Z * .035f), {.78f, .78f, .07f}, concrete, joint, .01f);
                geom_ops::append_mesh(pads, geom_ops::make_cylinder(.3f, .3f, .15f, 32, 1, rust, joint), at(p + Z * .07f));
                box(pads, at(p + Z * .25f), {.74f, .74f, .1f}, zinc, joint, .006f);
            }
        }
    }

    void abutments() {
        Mesh& c = layer("Stub abutments");
        Mesh& s_ = layer("Slope paving");
        Mesh& j = layer("Expansion joints");
        float side = .5f * width, under = top - depth, seat = under - .2f;
        for (float e : ends) {
            auto span = [&](float x0, float x1, float y0, float y1, float z0, float z1, float drip) {
                pour(c, brick({std::min(e * x0, e * x1), y0, z0}, {std::max(e * x0, e * x1), y1, z1}), .2f, drip, -20, concrete, abutment, .025f, {.24f, .226f, .192f});
            };
            span(half - .82f, half + .5f, -side, side, 3.4f, seat, seat);
            span(half + .04f, half + .42f, -side, side, seat - .05f, top - .15f, top);
            for (float s : ends) {
                // Cheek walls close the seat, returns run back into the crest.
                span(half - .84f, half + .45f, std::min(s * (side - .36f), s * (side + .02f)), std::max(s * (side - .36f), s * (side + .02f)), 3.4f, crown(side) - .32f, crown(side) - .3f);
                span(half + .35f, half + 3.35f, std::min(s * (side - .36f), s * (side + .015f)), std::max(s * (side - .36f), s * (side + .015f)), 4.1f, crown(curb) + .01f, crown(side));
                box(j, at({e * (half - .4f), s * .17f * width, seat + .1f}), {.5f, .62f, .2f}, rubber, joint, .012f);
            }
            // Panels follow the end slope between the toe kerb and the seat.
            float y1 = side + .35f;
            sheet(s_, 34, 80, paving, 20, -20, [&](float u, float v) {
                float x = lerpf(7.75f, half - .78f, u), y = lerpf(-y1, y1, v);
                float z = fill * (1 - (half + 2.3f - x) / 9.75f) + .13f;
                float groove = std::min(std::abs(std::remainder(x - 7.75f, 1.63f)), std::abs(std::remainder(y, 2.1f)));
                return Vec3{e * x, y * e, z - .012f * (1 - smoothstep(.0f, .06f, groove)) + .008f * fbm(Vec3{x, y, 1} * .8f + drift, 3)};
            }, {.215f, .204f, .176f});
            // Panel joints collect silt.
            Mesh& last = s_;
            for (size_t i = 0; i < last.positions.size(); ++i) {
                Vec3 p = last.positions[i];
                if (p.x * e < 0) continue;
                float groove = std::min(std::abs(std::remainder(std::abs(p.x) - 7.75f, 1.63f)), std::abs(std::remainder(p.y, 2.1f)));
                last.vertex_albedo[i] = last.vertex_albedo[i] * (1 - .42f * (1 - smoothstep(.02f, .1f, groove)));
            }
            for (float s : ends) {
                std::array<Vec3, 8> k;
                for (int i = 0; i < 8; ++i) {
                    float x = i & 1 ? half - .8f : 7.7f, z = fill * (1 - (half + 2.3f - x) / 9.75f) + .13f;
                    k[i] = {e * x, s * y1 + (i & 2 ? .12f : -.12f), z + (i & 4 ? .06f : -.5f)};
                }
                pour(s_, k, .3f, 9, -20, concrete, paving, .02f, {.225f, .212f, .184f});
            }
            pour(s_, brick({std::min(e * 7.5f, e * 7.78f), -y1 - .12f, -.5f}, {std::max(e * 7.5f, e * 7.78f), y1 + .12f, .19f}), .3f, .3f, -.3f, concrete, paving, .025f);
            // Strip seal between extruded steel rails, turned up at the parapets.
            float x = e * half;
            box(j, at({x + e * .005f, 0, top - .13f}), {.11f, 2 * curb, .07f}, rubber, joint, .008f);
            for (float o : ends)
                for (float s : ends) bar(j, {x + e * .005f + o * .075f, 0, top - .035f}, {x + e * .005f + o * .075f, s * curb, crown(curb) - .035f}, .05f, .085f, rust, joint, 0, Z, .004f);
        }
    }

    void stripe(Mesh& paint, float across, float w, MaterialId mat, bool upper, float a, float b) const {
        geom_ops::append_mesh(paint, patch(int((b - a) / .6f), 1, mat, marking, [&](float u, float v) {
            float x = lerpf(a, b, u), y = across + (v - .5f) * w;
            if (upper) return Vec3{x, y, crown(y) + .009f};
            return Vec3{-y, x, lower(y) + .009f};
        }));
    }
    void roadways() {
        Mesh& road = layer("Asphalt");
        auto pave = [&](float a, float b, float edge, bool upper, float frayed) {
            Mesh m = patch(int((b - a) / .3f), 40, bitumen, asphalt, [&](float u, float v) {
                float x = lerpf(a, b, u), y = lerpf(-edge, edge, v), rut = std::abs(std::abs(std::abs(y) - 1.83f) - .85f);
                float z = (upper ? crown(y) : lower(y)) - .006f * (1 - smoothstep(.1f, .45f, rut)) - frayed * smoothstep(edge - .3f, edge, std::abs(y) + .2f * gradient_noise({x * 1.3f, y, drift.x}));
                return upper ? Vec3{x, y, z} : Vec3{-y, x, z};
            });
            for (size_t i = 0; i < m.positions.size(); ++i) {
                Vec3 p = m.positions[i];
                float y = upper ? p.y : p.x;
                m.uvs[i] = {y / edge, 1};
                m.attrs[i].color_jitter = clampf(1.1f * fbm(p * .5f + drift, 4), -1, 1);
                m.attrs[i].wear = .3f * smoothstep(3.7f, edge, std::abs(y));
            }
            geom_ops::append_mesh(road, m);
        };
        pave(-half + .08f, half - .08f, curb + .02f, true, 0);
        pave(half + .1f, 62, curb - .1f, true, .16f);
        pave(-62, -half - .1f, curb - .1f, true, .16f);
        pave(-88, 88, 5.05f, false, .15f);
        Mesh& paint = layer("Lane markings");
        for (float s : ends) {
            for (auto [a, b] : {std::pair{-half + .09f, half - .09f}, {half + .1f, 62.f}, {-62.f, -half - .1f}}) {
                stripe(paint, s * .115f, .105f, yellow, true, a, b);
                stripe(paint, s * 3.66f, .125f, white, true, a, b);
            }
            stripe(paint, s * 3.66f, .125f, white, false, -88, 88);
        }
        for (float x = -86; x < 84; x += 12.2f) stripe(paint, 0, .11f, yellow, false, x, x + 3.05f);
    }

    // W-beam along a polyline sampler. `out_` points from the traffic to the posts.
    template <class F> void wbeam(float from, float to, F line) {
        constexpr Vec2 folds[] = {{.02f, -.156f}, {0, -.155f}, {-.079f, -.101f}, {-.084f, -.071f}, {-.004f, -.014f}, {-.004f, .014f},
                                  {-.084f, .071f}, {-.079f, .101f}, {0, .155f}, {.02f, .156f}};
        Mesh rail;
        auto frame = [&](float t) {
            auto [p, n] = line(t);
            return std::pair{p, normalize(n)};
        };
        for (size_t k = 1; k < std::size(folds); ++k)
            geom_ops::append_mesh(rail, patch(std::max(8, int(std::abs(to - from) / .4f)), 1, zinc, barrier, [&](float u, float v) {
                auto [p, n] = frame(lerpf(from, to, u));
                Vec2 f = v == 0 ? folds[k - 1] : folds[k];
                return p + n * f.x + Z * f.y;
            }));
        rail.double_sided = true;
        rail.name = "W-beam rail";
        out.meshes.push_back(std::move(rail));
        Mesh& posts = layer("Rail posts");
        int n = int(std::abs(to - from) / 1.905f);
        for (int i = 0; i <= n; ++i) {
            auto [p, d] = frame(lerpf(from, to, (i + .25f) / (n + .5f)));
            float tall = 1.55f;
            Mat4 f = along(p + d * .2f + Z * (.14f - tall / 2), d);
            box(posts, f, {.13f, .007f, tall}, zinc, barrier, 0);
            for (float o : ends) box(posts, f * at({o * .065f, 0, 0}), {.009f, .1f, tall}, zinc, barrier, 0);
            box(posts, along(p + d * .08f, d), {.13f, .1f, .33f}, zinc, barrier, .004f);
            auto b = Basis::from_normal(-d);
            place(bolt, Mat4::from_basis(b.tangent, b.bitangent, b.normal, p - d * -.002f));
        }
    }
    void guardrails() {
        for (float e : ends)
            for (float s : ends) {
                wbeam(half + 2.6f, half + 27, [&](float t) {
                    float dip = smoothstep(half + 22, half + 27, t), away = .02f * std::pow(std::max(0.f, t - half - 12), 1.7f);
                    return std::pair{Vec3{e * t, s * (curb + .09f + away), crown(curb) + .69f - .9f * dip}, Vec3{0, s, 0}};
                });
            }
        for (float e : ends)
            wbeam(-17, 17, [&](float t) {
                float dip = smoothstep(12.5f, 17, std::abs(t)), away = .55f * dip;
                return std::pair{Vec3{e * (5.35f + away), t, .74f - .95f * dip}, Vec3{e, 0, 0}};
            });
    }

    // Tapered pole on a pilaster behind the parapet, davit arm and flat LED head over the lane.
    void lighting() {
        Mesh& m = layer("Light pole");
        Mesh& c = layer("Pole pilaster");
        float x = -4.5f, y = .5f * width + .22f, base = crown(curb) + 1.1f, tall = 9.2f;
        pour(c, brick({x - .36f, .5f * width - .04f, crown(curb) - .42f}, {x + .36f, y + .34f, base}), .12f, base, -20, concrete, parapet, .03f, {.29f, .276f, .242f});
        box(m, at({x, y, base + .016f}), {.42f, .42f, .032f}, zinc, lamp, .004f);
        for (float a : ends)
            for (float b : ends) {
                rod(m, {x + a * .15f, y + b * .15f, base}, {x + a * .15f, y + b * .15f, base + .11f}, .014f, zinc, lamp, 8);
                place(bolt, at({x + a * .15f, y + b * .15f, base + .034f}) * Mat4::scale(1.4f));
            }
        geom_ops::append_mesh(m, geom_ops::make_cylinder(.105f, .06f, tall, 28, 12, zinc, lamp), at({x, y, base + .03f}));
        geom_ops::append_mesh(m, geom_ops::make_cylinder(.125f, .11f, .1f, 28, 1, zinc, lamp), at({x, y, base + .03f}));
        box(m, at({x + .1f, y, base + .65f}), {.02f, .11f, .24f}, zinc, lamp, .006f);
        std::vector<Vec2> ring;
        for (int k = 0; k < 14; ++k) ring.push_back({std::cos(k * kTwoPi / 14), std::sin(k * kTwoPi / 14)});
        std::vector<SweepKnot> path;
        for (int k = 0; k <= 7; ++k) {
            float t = k / 7.f;
            path.push_back({{x, y - 2.5f * t, base + tall - .25f + .85f * std::sin(t * kHalfPi)}, Vec2(lerpf(.052f, .033f, t))});
        }
        SweepOptions o;
        o.material = zinc;
        o.part = lamp;
        o.up = X;
        o.cap_ends = true;
        geom_ops::append_mesh(m, geom_ops::sweep_profile(ring, path, o));
        Vec3 head{x, y - 2.78f, base + tall + .6f};
        box(m, at(head), {.33f, .68f, .085f}, zinc, lamp, .025f);
        box(m, at(head - Y * .06f - Z * .047f), {.26f, .42f, .012f}, glass, lamp, .003f);
        for (int k = 0; k < 7; ++k) box(m, at(head + Vec3{-.12f + .04f * k, -.04f, .055f}), {.008f, .44f, .035f}, zinc, lamp, 0);
        rod(m, head + Z * .04f, head + Z * .13f, .035f, rubber, lamp, 12);
    }

    void landscape() {
        auto& h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 0;
        h.patch_radius = 60;
        h.slope_deg = 0;
        h.relief_amplitude = .06f;
        h.scatter_grass = false;
        h.preferred_target_z = 5;
        h.preferred_camera_dist = 36;
        auto grade = [&](CutoutVolume::Kind kind, float x, float dx, float dy, float level, float blend) {
            CutoutVolume v;
            v.kind = kind;
            v.center = {x, 0, 0};
            v.half_extents = {dx, dy, 1};
            v.target_z = level;
            v.blend_width = blend;
            v.surface_material = mat_id(B::MossLichen);
            out.cutouts.push_back(v);
        };
        // The modelled verge covers the crossing. The fill continues beyond it as a graded berm.
        for (float e : ends) grade(CutoutVolume::Kind::EmbankmentBerm, e * 98, 50, .5f * width + 1.2f, fill - .16f, 11);
        grade(CutoutVolume::Kind::FlattenPad, 0, 51, 55, -.45f, 4);

        MaterialId sod = adjust(finish(B::PineDuffLitter, "verge_sod/ground", {.07f, .083f, .034f}, .36f, .95f, {.09f, .078f, .045f}), [](PhysicalMaterial& m) { m.combustibility = .5f; });
        MaterialId till = finish(B::GravelRoad, "shoulder_gravel/ground", {.12f, .112f, .097f}, .15f, .92f, {.08f, .072f, .055f});
        constexpr float extent = 58;
        Mesh& m = out.meshes.emplace_back(patch(300, 260, sod, earth, [&](float u, float v) {
            float x = 2 * u - 1, y = 2 * v - 1;
            x = extent * x * (.6f + .4f * x * x);
            y = extent * y * (.6f + .4f * y * y);
            float rim = smoothstep(extent - 3, extent, std::max(std::abs(x), std::abs(y)));
            return Vec3{x, y, ground(x, y) - .3f * rim};
        }));
        m.name = "Embankments and verge";
        Vec3 far = out.custom_materials.get(mat_id(B::MossLichen)).reflectance.to_linear_srgb();
        float straw = cured();
        std::vector<MaterialId> cover;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], q = p + drift;
            float mottle = fbm(q * .45f, 4), fleck = gradient_noise(q * 5);
            float shoulder = 1 - smoothstep(5.6f, 7.4f, std::abs(p.x) + 1.4f * mottle);
            if (std::abs(p.x) > half) shoulder = std::max(shoulder, 1 - smoothstep(curb + .3f, curb + 1.5f, std::abs(p.y) + 1.1f * mottle));
            if (std::abs(p.y) < .5f * width + .8f && std::abs(p.x) < half) shoulder = 1;
            Vec3 lawn = lerp(Vec3{.066f, .08f, .031f}, Vec3{.168f, .138f, .075f}, saturate(.75f * straw * (.7f + 1.7f * mottle) + .05f * std::max(0.f, p.z))) * (1 + .4f * mottle + .22f * fleck);
            Vec3 grit = Vec3{.12f, .112f, .097f} * (1 + .55f * fleck + .4f * mottle);
            Vec3 c = lerp(lawn, grit, shoulder);
            float rim = smoothstep(extent - 18, extent - 3, std::max(std::abs(p.x), std::abs(p.y)) + 11 * mottle);
            c = lerp(c, far * (1.4f - .4f * rim + .3f * mottle * (1 - rim)), rim * (1 - shoulder));
            m.vertex_albedo.push_back({vmax(c, Vec3(.012f)), lerpf(lerpf(.35f, .3f, straw), 1.2f * luminance(grit), shoulder)});
            // Dither into the shader of the surrounding terrain.
            bool meadow = rim + .4f * fleck > .55f;
            cover.push_back(shoulder > .5f ? till : meadow ? mat_id(B::MossLichen) : sod);
        }
        for (size_t f = 0; f < m.triangle_count(); ++f) m.face_materials.push_back(cover[m.indices[3 * f]]);

        auto paved = [&](float x, float y, float r) {
            if (std::abs(x) < 5.1f + r) return true;
            if (std::abs(x) < half + 1 && std::abs(y) < .5f * width + .55f + r) return true;
            return std::abs(x) >= half + 1 && std::abs(y) < curb + .15f + r;
        };
        std::array<uint32_t, 6> clumps;
        float dry = cured();
        for (int i = 0; i < 6; ++i) clumps[i] = tuft(seed.child("tussock", i), grass, 110, i < 3 ? .24f : .13f, i < 3 ? .2f : .42f, saturate(dry + (i % 3 - 1) * .2f));
        for (int i = 0; i < 44000; ++i) {
            Rng r(seed.child("sward", i));
            Vec2 d = r.disk();
            float x = 52 * d.x, y = 52 * d.y, clump = fbm(Vec3{x, y, 0} * .4f + drift, 3);
            if (paved(x, y, .15f) || !r.chance(saturate(.6f + 1.3f * clump - .6f * (1 - smoothstep(5, 8, std::abs(x)))) * (1 - .9f * env.burn_severity))) continue;
            float size = r.range(.5f, 1.15f) * (1 + .5f * clump), spin = r.uniform() * kTwoPi, tone = r.range(.55f, 1.05f);
            int kind = r.range_int(0, 5);
            place(clumps[kind], at({x, y, ground(x, y) - .015f}) * yaw(spin) * Mat4::scale({size, size, size * (1 - .6f * env.snow_load)}), Vec3{tone * .95f, tone, tone * .82f});
        }
        std::array<uint32_t, 4> stones;
        for (int i = 0; i < 4; ++i) stones[i] = clast(seed.child("grit", i), i % 2 ? mat_id(B::GravelRoad) : mat_id(B::SierraGranite), stone, 1);
        for (int i = 0; i < 7000; ++i) {
            Rng r(seed.child("clast", i));
            float s = r.chance(.5f) ? 1.f : -1.f, x = s * r.range(5, 8.2f), y = r.normal(0, 12);
            if (std::abs(y) < 7 && std::abs(x) > 7.5f) continue;
            float size = .008f + .04f * std::pow(r.uniform(), 3.f), spin = r.uniform() * 6, tone = r.range(.5f, 1.2f);
            place(stones[i % 4], at({x, y, ground(x, y) + .3f * size}) * yaw(spin) * Mat4::scale({size, size * .8f, size * .7f}), Vec3(tone));
        }
        MaterialId leaf = finish(B::LiveGrass, "broom_leaf", {.05f, .082f, .03f}, .47f, .5f, {.12f, .08f, .03f});
        MaterialId needle = finish(B::PonderosaNeedleLive, "pine_needle", {.034f, .052f, .023f}, .43f, .46f, {.1f, .06f, .025f});
        std::array<uint32_t, 3> bushes, pines;
        for (int i = 0; i < 3; ++i) bushes[i] = shrub(seed.child("bush", i), brush, leaf, .08f, 85, .8f);
        for (int i = 0; i < 260; ++i) {
            Rng r(seed.child("thicket", i));
            float x = r.range(-50, 50), y = r.range(-50, 50), size = r.range(.4f, 1.3f), spin = r.uniform() * kTwoPi, tone = r.range(.65f, 1.1f);
            if (paved(x, y, 1.8f * size + .7f) || !r.chance(.35f + 1.7f * gradient_noise(Vec3{x, y, 0} * .13f + drift))) continue;
            place(bushes[i % 3], at({x, y, ground(x, y) - .06f}) * yaw(spin) * Mat4::scale({size, size, size * 1.05f}), Vec3{tone, tone, tone * .9f});
        }
        for (int i = 0; i < 3; ++i) pines[i] = conifer(seed.child("conifer", i), woods, needle, .16f + .03f * i);
        for (int i = 0; i < 380; ++i) {
            Rng r(seed.child("stand", i));
            float angle = r.uniform() * kTwoPi, radius = 27 + 62 * std::sqrt(r.uniform()), x = radius * std::cos(angle), y = radius * std::sin(angle);
            float size = 14 * r.range(.45f, 1.15f), spin = r.uniform() * kTwoPi, tone = r.range(.6f, 1.05f);
            bool sight = (y > 0 && y < 60 && std::abs(x) < 50) || (y < 0 && y > -60 && x < 0 && std::abs(x - .8f * y) < 26);
            if (sight || std::abs(y) < 16 || std::abs(x) < 10) continue;
            float z = std::max(std::abs(x), std::abs(y)) < 54 ? ground(x, y) : -.1f;
            place(pines[i % 3], at({x, y, z}) * yaw(spin) * Mat4::scale(size), Vec3(tone));
        }
        // The lower road bends out of sight behind a closed stand.
        for (int i = 0; i < 90; ++i) {
            Rng r(seed.child("bend", i));
            float x = r.range(-26, 26), y = (i % 2 ? 1.f : -1.f) * r.range(90, 112), size = r.range(8, 15), spin = r.uniform() * kTwoPi, tone = r.range(.6f, 1.05f);
            place(pines[i % 3], at({x, y, -.8f}) * yaw(spin) * Mat4::scale(size), Vec3(tone));
        }
    }

    void build() {
        Mesh head = geom_ops::make_cylinder(.021f, .02f, .006f, 14, 1, zinc, barrier);
        geom_ops::append_mesh(head, geom_ops::make_cylinder(.013f, .012f, .014f, 6, 1, zinc, barrier), at({0, 0, .006f}));
        bolt = stock("Bolt head", head);
        superstructure();
        piers();
        abutments();
        lighting();
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.min.z = std::max(out.bounds.min.z, -.4f);
        roadways();
        guardrails();
        landscape();
        out.estimated_mass_kg = 1.95e4 * 2 * half * width / 12 + 3.6e5;
        complete(0);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "concrete_box_girder_span";
    out.category = "structure.bridge";
    out.meshes.reserve(48);
    float half = .5f * clampf(params.get_float("length", 30), 27, 34), width = clampf(params.get_float("width", 12), 10.5f, 14);
    Overpass bridge{{out, seed, env}, half, width};
    bridge.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_box_girder_span", "structure.bridge",
                    "Prestressed trapezoidal box-girder overpass on flared hammerhead piers with Jersey parapets above a two-lane underpass", generate)
