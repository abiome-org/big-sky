#pragma once

// Leaves, shoots and sampled stems shared by the understory plugins. Header only, so each plugin stays one module.

#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <string>
#include <string_view>

namespace sierra::plantkit {

using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

inline constexpr Vec3 up{0, 0, 1};
inline constexpr float golden = 2.39996323f;

inline Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

inline CurveSet strands(const char* name, MaterialId material, PartId part, Type type = Type::RoundBSpline) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = material;
    c.part = part;
    return c;
}

// Local X runs along the shoot and local Z is its upper face, so flat sprays keep facing the sky.
inline Mat4 planar(Vec3 p, Vec3 axis, float roll, Vec3 size) {
    Vec3 x = normalize(axis);
    Vec3 level = std::abs(x.z) > .995f ? Basis::from_normal(x).tangent : normalize(cross(up, x));
    Vec3 y = level * std::cos(roll) + cross(x, level) * std::sin(roll);
    return Mat4::from_basis(x * size.x, y * size.y, cross(x, y) * size.z, p);
}

// The centreline of a stem or twig. Laterals attach to the points its curve is built from.
struct Path {
    std::vector<Vec3> points;
    std::vector<float> radii;

    std::pair<size_t, float> locate(float t) const {
        float x = saturate(t) * float(points.size() - 1);
        size_t i = std::min(size_t(x), points.size() - 2);
        return {i, x - float(i)};
    }
    Vec3 at(float t) const {
        auto [i, f] = locate(t);
        return lerp(points[i], points[i + 1], f);
    }
    float radius(float t) const {
        auto [i, f] = locate(t);
        return lerpf(radii[i], radii[i + 1], f);
    }
    Vec3 direction(float t) const {
        size_t i = locate(t).first;
        return normalize(points[i + 1] - points[i]);
    }
    float span() const {
        float s = 0;
        for (size_t i = 1; i < points.size(); ++i) s += length(points[i] - points[i - 1]);
        return s;
    }
};

inline MaterialId wood_material(MaterialLibrary& lib, B base, const char* name, Vec3 rgb, float nir, float rough,
                                float bump, float scale) {
    auto m = lib.get(mat_id(base));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.weathering_tint = rgb * .55f;
    m.roughness = rough;
    m.bump_strength = bump;
    m.bump_scale = scale;
    m.coat_roughness = .6f;
    m.density_kg_m3 = 520;
    m.combustibility = .4f;
    return lib.register_material(m);
}

inline MaterialId leaf_material(MaterialLibrary& lib, const std::string& name, Vec3 rgb, float nir, Vec3 through,
                                float coat, float rough) {
    auto m = lib.get(mat_id(B::LiveGrass));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.transmittance = Spectrum12::from_rgb_and_nir(through, .82f * nir);
    m.weathering_tint = rgb * Vec3{1.5f, 1.15f, .9f};
    m.roughness = rough;
    m.coat_weight = coat;
    m.coat_roughness = .34f;
    m.bump_strength = .04f;
    m.bump_scale = 180;
    m.density_kg_m3 = 760;
    return lib.register_material(m);
}

enum class Outline { Ovate, Oak, Maple };

struct Leaf {
    Outline outline = Outline::Ovate;
    float width = .5f;  // full width over length
    float widest = .4f; // where an ovate leaf is broadest, from the base
    float teeth = .06f; // depth of the serration over the half width
    float fold = .25f;  // rise of the halves about the midrib
    float curl = .15f;  // droop of the tip over the length
};

// One leaf as a folded sheet from its joint with the petiole. The midrib is a shade lighter than the blade.
inline void add_leaf(Mesh& m, Rng& r, const Leaf& leaf, Vec3 base, Vec3 axis, Vec3 face, float len, MaterialId mat, float tint) {
    axis = normalize(axis);
    Vec3 side = normalize(cross(face, axis)), top = cross(axis, side);
    float fold = leaf.fold * r.range(.5f, 1.4f), curl = leaf.curl * r.range(.2f, 1.8f), twist = r.range(-.3f, .3f);
    float ripple = r.uniform() * kTwoPi;
    auto put = [&](float x, float y, float light) {
        float v = std::abs(y);
        Vec3 p = base + axis * (x * len * (1 - .18f * curl * curl * x)) + side * (y * len)
               + top * (len * (fold * v - curl * x * x + twist * y * x + .035f * v * std::sin(13 * x + ripple + 2 * y)));
        m.positions.push_back(p);
        m.uvs.push_back({.5f + y, x});
        SurfaceAttrs a;
        a.color_jitter = clampf(tint + light, -1, 1);
        a.ao = .9f;
        a.sky_exposure = .75f;
        m.attrs.push_back(a);
        return uint32_t(m.positions.size() - 1);
    };
    auto tri = [&](uint32_t a, uint32_t b, uint32_t c) {
        m.indices.insert(m.indices.end(), {a, b, c});
        m.face_materials.push_back(mat);
    };
    if (leaf.outline == Outline::Maple) {
        // Half of a five-lobed blade, from the sinus round to the middle lobe's tip.
        constexpr std::array<Vec2, 15> half{{{-.03f, .05f}, {-.10f, .16f}, {-.02f, .24f}, {-.03f, .40f}, {.10f, .33f}, {.19f, .24f},
                                             {.33f, .39f}, {.42f, .40f}, {.60f, .54f}, {.54f, .33f}, {.46f, .13f}, {.66f, .15f},
                                             {.70f, .24f}, {.80f, .09f}, {1.f, 0}}};
        uint32_t hub = put(.16f, 0, .35f);
        uint32_t tip = put(1, 0, .1f), sinus = put(0, 0, .3f);
        for (float hand : {1.f, -1.f}) {
            uint32_t last = sinus;
            for (size_t i = 0; i + 1 < half.size(); ++i) {
                float wobble = r.range(.93f, 1.07f);
                uint32_t next = put(half[i].x, half[i].y * hand * wobble * leaf.width * 1.05f, -.12f);
                hand > 0 ? tri(hub, next, last) : tri(hub, last, next);
                last = next;
            }
            hand > 0 ? tri(hub, tip, last) : tri(hub, last, tip);
        }
        return;
    }
    std::array<float, 12> at{}, wide{};
    int rows;
    if (leaf.outline == Outline::Oak) {
        constexpr std::array<float, 12> t{0, .10f, .19f, .27f, .37f, .45f, .55f, .64f, .72f, .81f, .90f, 1};
        constexpr std::array<float, 12> w{.03f, .22f, .13f, .52f, .24f, .30f, 1.f, .36f, .44f, .80f, .30f, .10f};
        rows = 12;
        for (int i = 0; i < rows; ++i) at[size_t(i)] = t[size_t(i)], wide[size_t(i)] = w[size_t(i)];
    } else {
        rows = 8;
        for (int i = 0; i < rows; ++i) {
            float t = float(i) / float(rows - 1);
            // The exponent moves the broadest part to `widest`.
            float s = std::pow(t, std::log(.5f) / std::log(clampf(leaf.widest, .2f, .8f)));
            float w = std::pow(std::max(0.f, 4 * s * (1 - s)), .62f);
            at[size_t(i)] = t;
            wide[size_t(i)] = std::max(w * (1 + leaf.teeth * (i % 2 ? 1.f : -1.f)), .02f);
        }
    }
    uint32_t mid = 0, left = 0, right = 0;
    for (int i = 0; i < rows; ++i) {
        float t = at[size_t(i)], w = .5f * leaf.width * wide[size_t(i)];
        float ahead = leaf.outline == Outline::Oak ? .16f * wide[size_t(i)] * (1 - t) : .10f * w;
        uint32_t c = put(t, 0, .35f);
        uint32_t a = put(std::min(1.f, t + ahead), w * r.range(.94f, 1.06f), -.1f);
        uint32_t b = put(std::min(1.f, t + ahead), -w * r.range(.94f, 1.06f), -.1f);
        if (i) {
            tri(mid, c, a);
            tri(mid, a, left);
            tri(mid, b, c);
            tri(mid, right, b);
        }
        mid = c;
        left = a;
        right = b;
    }
}

struct SprayStyle {
    Leaf leaf;
    float length = .32f;      // of the twig
    float leaf_length = .08f; // of the largest leaves
    int nodes = 8;
    bool opposite = false;
    int leaflets = 1;         // more than one makes the leaf pinnate
    float petiole = .15f;     // over the leaf length
    float whorled = 0;        // 1 crowds the leaves at the tip of the twig
    float droop = .2f;        // of the leaves below the plane of the spray
    float zigzag = .02f;
    float cover = 1;          // share of the leaves still on the twig
    float girth = .0016f;
};

// A twig along +X that spreads its leaves into one plane, as shoots do in shade. `twig` and `foliage` are parts.
inline Prototype leaf_spray(Seed seed, const SprayStyle& s, MaterialId bark, std::span<const MaterialId> greens, PartId twig,
                            PartId foliage, const char* name) {
    Rng r(seed);
    Prototype p;
    p.name = name;
    auto wood = strands("Twig", bark, twig);
    Mesh leaves;
    leaves.name = "Leaves";
    leaves.default_material = greens[0];
    leaves.default_part = foliage;
    leaves.double_sided = true;
    float bow = r.range(-.08f, .08f), sag = r.range(.02f, .12f);
    Path axis;
    for (int i = 0; i <= s.nodes; ++i) {
        float t = float(i) / float(s.nodes);
        float kink = (i % 2 ? 1.f : -1.f) * s.zigzag * s.length * (i ? 1 : 0);
        axis.points.push_back({s.length * t, s.length * bow * t * t + kink, -s.length * sag * t * t});
        axis.radii.push_back(lerpf(s.girth, .0006f, t));
    }
    wood.add_strand(axis.points, axis.radii);
    float flip = r.chance(.5f) ? 1.f : -1.f;
    auto one = [&](Vec3 from, Vec3 dir, float len) {
        Vec3 joint = from + dir * (s.petiole * len);
        wood.add_strand({from, lerp(from, joint, .5f) + up * (.03f * len), joint}, {.0007f, .0005f, .0005f});
        MaterialId mat = greens[size_t(r.range_int(0, int(greens.size()) - 1))];
        float tint = r.range(-.55f, .45f);
        if (s.leaflets == 1) {
            Vec3 lay = normalize(dir - up * (s.droop * r.range(.3f, 1.7f)));
            Vec3 face = normalize(up + r.unit_sphere() * .32f);
            add_leaf(leaves, r, s.leaf, joint, lay, face, len, mat, tint);
            return;
        }
        // Pinnate leaf: pairs of leaflets along a rachis and one at its end.
        int pairs = s.leaflets / 2;
        float rachis = 1.15f * len;
        Vec3 lay = normalize(dir - up * (.6f * s.droop)), across = normalize(cross(up, lay));
        Vec3 end = joint + lay * rachis - up * (.12f * rachis);
        wood.add_strand({joint, lerp(joint, end, .5f) + up * (.05f * rachis), end}, {.0011f, .0009f, .0006f});
        for (int k = 0; k <= pairs; ++k) {
            float t = pairs ? lerpf(.28f, 1.f, float(k) / float(pairs)) : 1;
            Vec3 foot = lerp(joint, end, t) + up * (.16f * rachis * t * (1 - t));
            for (float hand : {1.f, -1.f}) {
                bool last = k == pairs;
                if (last && hand < 0) break;
                Vec3 aim = normalize(last ? lay : lay * .45f + across * hand - up * (s.droop * r.range(.2f, 1.2f)));
                Vec3 face = normalize(up + r.unit_sphere() * .25f);
                add_leaf(leaves, r, s.leaf, foot, aim, face, len * .72f * r.range(.85f, 1.1f), mat, tint);
            }
        }
    };
    for (int i = 0; i < s.nodes; ++i) {
        float jitter = r.range(-.2f, .2f);
        float t = (i + 1 + jitter) / float(s.nodes);
        t = lerpf(t, 1 - .10f * (1 - t), s.whorled);
        // Leaves are smaller at the base of the shoot and at its growing tip.
        float grown = lerpf(.62f, 1.f, smoothstep(0, .35f, t)) * lerpf(1.f, .7f, smoothstep(.85f, 1.f, t));
        Vec3 d = axis.direction(std::min(t, .98f)), from = axis.at(t);
        for (int k = 0; k < (s.opposite ? 2 : 1); ++k) {
            float hand = (s.opposite ? (k ? -1.f : 1.f) : (i % 2 ? 1.f : -1.f)) * flip;
            float open = r.range(.75f, 1.2f), lift = r.range(-.12f, .18f), len = s.leaf_length * grown * r.range(.78f, 1.12f);
            Vec3 side = Vec3{-d.y, d.x, 0} * hand;
            if (s.whorled > .5f) side = Basis::from_normal(d).to_world(radial(i * golden + k));
            Vec3 dir = normalize(d * std::cos(open) + side * std::sin(open) + up * lift);
            if (r.chance(s.cover)) one(from, dir, len);
        }
    }
    if (r.chance(s.cover)) one(axis.points.back(), axis.direction(1), s.leaf_length * r.range(.75f, 1.f));
    if (!leaves.empty()) {
        geom_ops::compute_normals(leaves);
        p.meshes.push_back(std::move(leaves));
    }
    p.curves.push_back(std::move(wood));
    return p;
}

inline uint32_t add_group(AssetGeometry& out, Prototype p) {
    uint32_t id = out.add_prototype(std::move(p));
    out.instances.push_back({id, {}, {}});
    return id;
}

// Leaves inside and low in a crown see less sky, so they stay darker than those at its edge.
inline InstanceState leaf_light(Rng& r, float open, float spread = .13f) {
    float tone = lerpf(.66f, 1.08f, saturate(open)) * r.range(1 - spread, 1 + spread), warm = r.range(-.07f, .09f);
    InstanceState s;
    s.instance_id = uint32_t(r.next_u64());
    s.tint_scale = {tone * (1 + warm), tone, tone * (1 - warm)};
    s.nir_scale = lerpf(.9f, 1.04f, saturate(open));
    return s;
}

// Share of the summer foliage that is out, and how far it has turned, for a season from 0 (winter) through .5 (summer).
inline float leaf_out(float season) { return smoothstep(.13f, .28f, season) * (1 - smoothstep(.82f, .95f, season)); }
inline float turned(float season) { return smoothstep(.64f, .82f, season); }

inline void forest_hint(AssetGeometry& out, float height, float width) {
    auto& h = out.terrain_hint;
    h.ground_material = h.accent_material = mat_id(B::PineDuffLitter);
    h.accent_radius = 0;
    h.grass_density = .25f;
    h.relief_amplitude = 0;
    h.slope_deg = 0;
    h.preferred_target_z = .48f * height;
    h.preferred_camera_dist = std::max(.9f, 1.5f * std::max(height, .8f * width));
}

} // namespace sierra::plantkit
