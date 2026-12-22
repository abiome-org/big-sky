#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1}, forward{1, 0, 0}, sideways{0, 1, 0};
constexpr float golden = 2.39996323f;
constexpr int fronds = 8;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

CurveSet strands(const char* name, MaterialId material, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = material;
    c.part = part;
    return c;
}

// Local X runs along the branchlet and local Z is its upper face, so a spray
// keeps facing the sky whichever way its bough points.
Mat4 planar(Vec3 p, Vec3 axis, float roll, float size) {
    Vec3 x = normalize(axis);
    Vec3 level = std::abs(x.z) > .999f ? Basis::from_normal(x).tangent : normalize(cross(up, x));
    Vec3 y = level * std::cos(roll) + cross(x, level) * std::sin(roll);
    return Mat4::from_basis(x * size, y * size, cross(x, y) * size, p);
}

// Local Z follows the axis. Used for cones and litter.
Mat4 upright(Vec3 p, Vec3 axis, float roll, float size) {
    Basis f = Basis::from_normal(axis);
    Vec3 x = f.to_world(radial(roll));
    return Mat4::from_basis(x * size, cross(f.normal, x) * size, f.normal * size, p);
}

// One point of the bole surface: radial relief in metres and its reflectance.
struct Skin {
    float lift;
    Vec3 rgb;
    float nir, shade;
};

struct Root {
    float angle, width, strength;
};

// Seed scales wind around the spindle in the golden angle. Local Z runs from
// the stalk to the apex; gape is how far a mature scale leans away from it.
struct ConeShape {
    float length, width, scale_width, gape, cup;
    int scales;
    float blunt; // Lower exponents keep the girth nearly constant to the ends
};

float cone_bulge(const ConeShape& c, float t) {
    return std::pow(saturate(4 * t * (1 - t)), c.blunt) * (1.1f - .24f * t);
}

Mesh cone_scales(Seed key, const ConeShape& c, MaterialId material, PartId part) {
    Mesh m = geom_ops::make_cylinder(.13f * c.width, .06f * c.width, .92f * c.length, 8, 1, material, part);
    m.double_sided = true;
    float reach = .52f * c.width / std::sin(c.gape);
    for (int i = 0; i < c.scales; ++i) {
        Rng r(key.child("scale", i));
        float t = (i + .5f) / c.scales;
        Vec3 x = radial(i * golden + r.range(-.05f, .05f)), y = cross(up, x);
        float bulge = std::max(.16f, cone_bulge(c, t));
        float gape = c.gape * r.range(.88f, 1.12f) * (1.12f - .5f * t);
        float len = reach * bulge * r.range(.93f, 1.05f);
        float half = .5f * c.scale_width * (.45f + .55f * bulge) * r.range(.92f, 1.08f);
        float tint = r.range(-.6f, .5f);
        Vec3 d = x * std::sin(gape) + up * std::cos(gape), n = cross(d, y);
        Vec3 foot = up * (c.length * (.02f + .88f * t)) + x * (.05f * c.width);
        for (int j = 0; j <= 3; ++j) {
            float v = j / 3.f;
            for (int k = 0; k <= 4; ++k) {
                float u = (k - 2) * .5f;
                float ragged = j == 3 ? r.range(-.03f, .03f) : 0;
                Vec3 p = foot + d * (len * (v * (1 - .17f * u * u * v) + ragged))
                       + y * (half * u * (.25f + .75f * std::sqrt(v)))
                       - n * (c.cup * len * (v * v - .35f * u * u * v));
                uint32_t q = m.positions.size();
                m.positions.push_back(p);
                SurfaceAttrs a;
                a.ao = .22f + .78f * v;
                a.color_jitter = clampf(tint - .35f + .6f * v, -1, 1);
                m.attrs.push_back(a);
                if (j && k) m.indices.insert(m.indices.end(), {q - 6, q - 5, q, q - 6, q, q - 1});
            }
        }
    }
    m.uvs.clear();
    m.tangents.clear();
    geom_ops::compute_normals(m);
    return m;
}

struct Redcedar {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Fluted bole", "tree.trunk");
    PartId roots = out.register_part("Buttress roots", "tree.root");
    PartId limbs = out.register_part("J-curved boughs", "tree.branch");
    PartId dead = out.register_part("Shaded-out limbs", "tree.deadwood");
    PartId twig = out.register_part("Branchlet axes", "tree.twig");
    PartId foliage = out.register_part("Scale-leaf sprays", "tree.foliage");
    PartId cones = out.register_part("Seed cones", "tree.cone");
    PartId litter = out.register_part("Shed sprays and windfall", "ground.litter");
    PartId stones = out.register_part("Mossy cobbles", "ground.rock");
    PartId grass = out.register_part("Sword fern", "ground.understory");
    MaterialId bark, limb_bark, deadwood, shoot_wood, mature, flush, straw, scales, fern_leaf;
    std::vector<Root> buttress;
    float height, top, radius, crown, spread, phase, density;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0, snow_id = 0;

    static constexpr float taper = .98f, butt_swell = .30f, flare_scale = .66f, flare_decay = .70f;
    static constexpr float wood_density = 310;

    Redcedar(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(31, 36) * (.72f + .43f * env.age)), 5, 70);
        // Redcedar tapers fast from a swollen butt.
        radius = .5f * clampf(params.get_float("dbh", height * r.range(.036f, .042f) * (.66f + .52f * env.age)), .12f, 5);
        float ratio = params.get_float("crown_ratio", r.range(.88f, .93f) - .10f * env.age);
        crown = height * (1 - clampf(ratio, .3f, .97f));
        spread = params.get_float("crown_radius", height * r.range(.158f, .176f));
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * (height * (r.range(.005f, .014f) + .06f * env.wind_damage));
        top = height * (env.wind_damage > .7f ? 1 - .5f * (env.wind_damage - .35f) * (1 - crown / height) : 1);
        tree.name = "Thuja plicata";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Redcedar bast";
        m.reflectance = Spectrum12::from_rgb_and_nir({.132f, .070f, .043f}, .36f);
        m.weathering_tint = {.072f, .056f, .044f};
        m.roughness = .93f;
        m.coat_roughness = .68f;
        m.bump_scale = 105;
        m.bump_strength = .85f;
        m.density_kg_m3 = 320;
        bark = lib.register_material(m);
        m.name = "Redcedar limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.106f, .066f, .046f}, .31f);
        limb_bark = lib.register_material(m);
        m.name = "Redcedar branchlets";
        m.reflectance = Spectrum12::from_rgb_and_nir({.112f, .066f, .032f}, .28f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Silvered cedar";
        m.reflectance = Spectrum12::from_rgb_and_nir({.142f, .122f, .101f}, .28f);
        deadwood = lib.register_material(m);

        // THPL leaf optics from the species index. Its sprays are glossier
        // and yellower than those of the needle-leaved conifers.
        Spectrum12 leaf{{.05037f, .05078f, .05443f, .10777f, .14064f, .09371f, .07172f, .05045f, .32857f, .50895f,
                         .51394f, .49755f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00002f, .00006f, .001f, .0339f, .051f, .0217f, .01f, .0008f, .24589f, .37571f, .37096f,
                            .37099f}};
        m.roughness = .5f;
        m.coat_weight = .08f;
        m.coat_roughness = .38f;
        m.weathering_tint = {.046f, .050f, .020f};
        auto sprays = [&](const char* name, float gain, Vec3 hue) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i) {
                float tint = i < 3 ? hue.z : i < 5 ? hue.y : hue.x;
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain * tint : 1);
            }
            return lib.register_material(m);
        };
        mature = sprays("Redcedar scale leaves", .45f, {.92f, 1, .54f});
        float spring = 1 - smoothstep(.04f, .22f, std::abs(env.season - .38f));
        // Winter cold bronzes the exposed tips.
        float bronze = 1 - smoothstep(.04f, .18f, std::min(env.season, 1 - env.season));
        flush = sprays("Redcedar growing tips", .70f + .25f * spring, {1 + .35f * bronze, 1 - .12f * bronze, .5f});
        m.name = "Sword fern";
        m.reflectance = Spectrum12::from_rgb_and_nir({.034f, .074f, .018f}, .47f);
        fern_leaf = lib.register_material(m);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Flagged cedar sprays";
        m.reflectance = Spectrum12::from_rgb_and_nir({.170f, .080f, .030f}, .42f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Redcedar cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir({.150f, .088f, .043f}, .32f);
        m.bump_scale = 700;
        m.bump_strength = .2f;
        scales = lib.register_material(m);
    }

    // The ultimate twigs are flattened chains of paired scale leaves, about
    // 2 mm across. A scalloped radius gives each pair its shoulder.
    void scale_twig(CurveSet& set, Rng& r, Vec3 foot, Vec3 dir, float len) const {
        float w = r.range(.00098f, .00128f), tint = r.range(-.6f, .5f);
        Vec3 bend = dir * len;
        Vec3 tip = foot + bend - up * (.10f * len);
        set.add_strand({foot, foot + bend * .33f, foot + bend * .4f, foot + bend * .8f - up * (.05f * len), tip},
                       {w * .8f, w * 1.12f, w * .84f, w * 1.05f, w * .45f}, tint);
    }

    // A spray is a fern-like plane, three orders of alternate branching deep.
    // Its arms arch forwards and their tips hang free of the plane.
    void sprays() {
        for (int v = 0; v < fronds; ++v) {
            Prototype p;
            p.name = "Drooping flat spray " + std::to_string(v);
            p.curves.push_back(strands("Axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Mature sprays", mature, foliage));
            p.curves.push_back(strands("Growing tips", flush, foliage));
            p.curves.push_back(strands("Flagged sprays", straw, foliage));
            Seed key = seed.child("frond", v);
            Rng r(key);
            float len = r.range(.48f, .62f), sag = r.range(.04f, .22f), veer = r.range(-.16f, .16f);
            auto axis = [&](float t) { return Vec3{t * len, veer * len * t * t, -sag * len * t * t}; };
            p.curves[0].add_strand({{}, axis(.3f), axis(.65f), axis(1)}, {.0034f, .0026f, .0017f, .0008f});
            float flagged = (.05f + .22f * smoothstep(.58f, .74f, env.season)) * (1.3f - .7f * env.moisture);
            int arms = int(r.range(15, 19) * std::sqrt(density));
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .03f + .95f * (j + .4f * b.uniform()) / arms;
                float hand = j % 2 ? 1.f : -1.f;
                float yaw = hand * b.range(.70f, 1.0f) * (1 - .35f * t);
                float shape = std::sin(kPi * std::pow(.16f + .80f * t, .72f));
                float reach = len * (.08f + .34f * shape) * b.range(.62f, 1.18f);
                float limp = b.range(.05f, .42f), warp = b.range(-.12f, .12f);
                Vec3 base = axis(t), d = radial(yaw) + up * warp, inward = radial(yaw * .35f);
                auto at = [&](float u) { return base + (d * (1 - .3f * u) + inward * (.3f * u)) * (u * reach) - up * (limp * reach * u * u); };
                bool brown = b.chance(flagged * (1 - smoothstep(.25f, .7f, t)));
                p.curves[brown ? 3 : 1].add_strand({base, at(.35f), at(.7f), at(1)}, {.0015f, .0015f, .0013f, .0007f},
                                                   b.range(-.5f, .3f));
                int twigs = std::max(4, int(reach * 88));
                for (int k = 0; k < twigs; ++k) {
                    Rng f(arm.child("twig", k));
                    float u = .06f + .92f * (k + .4f * f.uniform()) / twigs;
                    float side = k % 2 ? 1.f : -1.f;
                    Vec3 along = normalize(at(std::min(1.f, u + .05f)) - at(u - .05f));
                    Vec3 cross_dir = normalize(cross(up, along)) * side;
                    Vec3 e = normalize(along * f.range(.75f, 1.05f) + cross_dir);
                    float extent = reach * (.34f - .22f * u) * f.range(.75f, 1.15f) + .008f;
                    Vec3 q = at(u);
                    auto& set = p.curves[brown ? 3 : u > .66f || t > .85f ? 2 : 1];
                    Vec3 drop = up * (f.range(.02f, .30f) * extent);
                    set.add_strand({q, q + e * (.55f * extent) - drop * .3f, q + e * extent - drop}, {.0013f, .00125f, .0007f},
                                   f.range(-.5f, .4f));
                    int leaves = std::clamp(int(extent * 230), 2, 9);
                    for (int l = 0; l < leaves; ++l) {
                        float s = .12f + .84f * (l + .5f) / leaves;
                        Vec3 n = normalize(cross(up, e)) * (l % 2 ? 1.f : -1.f);
                        Vec3 g = normalize(e * f.range(.8f, 1.2f) + n);
                        scale_twig(set, f, q + e * (s * extent) - drop * (s * s), g, f.range(.008f, .017f) * (1.1f - .5f * s));
                    }
                }
            }
            prototype(std::move(p));
        }
    }

    // Leathery oval cones a centimetre long, crowded upright on short stalks.
    void cone() {
        ConeShape c{.0125f, .0095f, .0062f, .46f, .10f, 10, .30f};
        Mesh one = cone_scales(seed.child("cone"), c, scales, cones);
        Prototype p;
        p.name = "Cone cluster";
        Mesh all;
        all.default_material = scales;
        all.default_part = cones;
        all.double_sided = true;
        auto stalks = strands("Stalks", shoot_wood, cones, Type::RoundBSpline);
        for (int i = 0; i < 18; ++i) {
            Rng r(seed.child("cluster", i));
            Vec2 xy = r.disk() * .055f;
            Vec3 foot{xy.x, xy.y, r.range(-.004f, .006f)};
            Vec3 tilt = r.unit_sphere() * .4f;
            Vec3 d = normalize(up + tilt);
            float roll = r.uniform() * kTwoPi;
            float size = r.range(.8f, 1.15f);
            geom_ops::append_mesh(all, one, upright(foot + d * .006f, d, roll, size), r.range(-.3f, .3f));
            stalks.add_strand({foot - d * .003f, foot + d * .002f, foot + d * .007f}, {.0008f, .0008f, .001f});
        }
        p.meshes.push_back(std::move(all));
        p.curves.push_back(std::move(stalks));
        cone_id = prototype(std::move(p));
    }

    // Long interlaced strips of bast, a couple of centimetres wide. They fade
    // to grey outside and stay cinnamon where a strip has torn away.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * std::min(radius, 1.f) + up * z + Vec3{6.1f, 1.9f, phase};
        float old = (1 - smoothstep(.35f, .95f, z / height)) * (.55f + .6f * env.age);
        float warp = gradient_noise(q * Vec3{4, 4, .8f});
        float fibre = gradient_noise(q * Vec3{58, 58, 2.4f} + Vec3(.8f * warp));
        float fine = fbm(q * Vec3{30, 30, 3}, 3);
        Vec2 cell = worley_noise(q * Vec3{15, 15, .85f} + Vec3(.8f * warp + .12f * fine));
        float strip = smoothstep(.01f, .24f, cell.y - cell.x);
        Vec2 slab = worley_noise(q * Vec3{6.5f, 6.5f, .62f} + Vec3(.5f * warp));
        float furrow = 1 - smoothstep(.01f, .14f, slab.y - slab.x);
        float shade = saturate(.24f + .66f * strip + .34f * fine + .24f * fibre - .42f * furrow);
        float torn = smoothstep(.14f, .42f, gradient_noise(q * Vec3{8, 8, .9f} + up * 4) + .2f * fibre);
        Vec3 outer = lerp({.128f, .080f, .054f}, {.150f, .118f, .094f}, saturate(env.weathering * (.7f + warp)));
        Vec3 rgb = lerp({.034f, .017f, .011f}, lerp(outer, {.168f, .076f, .038f}, .8f * torn), smoothstep(.12f, .8f, shade));
        float damp = .3f * d.y + .9f * warp + .8f * env.moisture - .20f * z;
        float moss = .8f * smoothstep(.2f, .65f, damp + .3f * fine);
        rgb = lerp(rgb, {.042f, .062f, .015f}, moss);
        // Flutes between the buttresses run well up the stem.
        float flute = 0;
        for (const auto& b : buttress) {
            float off = std::remainder(a - b.angle, kTwoPi) / (1.25f * b.width);
            flute += b.strength * std::exp(-off * off);
        }
        float folds = .17f * r * (flute - .55f) * (1 - smoothstep(.04f, .42f, z / height));
        float depth = std::min(.021f, .055f * r) * old + .0015f;
        return {folds + depth * (strip - .6f + .6f * fine + .35f * fibre - .9f * furrow - .3f * torn), rgb,
                .13f + .22f * shade, shade};
    }

    // Secondary branches spill off both sides of a bough, and their sprays
    // hang like shingled curtains.
    void lateral(Seed key, int parent, Vec3 dir, float reach, float light, float hang) {
        Rng r(key);
        Vec3 p = tree.nodes[parent].pos;
        float width = std::min(.55f * tree.nodes[parent].radius, .0032f + .0075f * reach);
        int steps = std::clamp(int(reach * 4.6f + .5f), 1, 7);
        int node = parent;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            Vec3 wander = b.unit_sphere() * .12f;
            dir = normalize(dir + wander - up * (hang * .30f));
            p += dir * (reach / steps);
            node = tree.add_node({p, std::max(.0022f, lerpf(width, .0022f, t)), node, limb_bark, limbs, 2, 1 - .8f * t});
            float bright = light * (.74f + .26f * t);
            Vec3 side = normalize(cross(up, dir) + dir * .001f);
            if (j == steps) spray(joint, p - dir * .06f, dir - up * .15f, .82f, bright, .6f);
            float hand = (j + int(key.value & 1)) % 2 ? 1.f : -1.f;
            float along = b.range(.45f, 1.1f);
            spray(joint.child("side"), p, dir * along + side * hand - up * (hang * b.range(.35f, 1.3f)), .76f, bright, .8f);
            if (!b.chance(.42f * density)) continue;
            float fall = b.range(.4f, 1.2f);
            spray(joint.child("curtain"), p, dir * .5f - side * (.6f * hand) - up * (hang * fall), b.range(.62f, .95f), .9f * bright, .9f);
        }
    }

    // The bough leaves the bole level, swoops down, then turns up at the
    // tip: a stretched J, flattest near the top of the crown.
    void bough(Seed key, float z, float angle, float reach) {
        Rng r(key);
        float level = saturate((z - crown) / (height - crown));
        int base = std::min(leader - 1, at_height(z));
        float width = std::min(.42f * tree.nodes[base].radius, .006f + .0125f * reach);
        float exposed = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.022f + env.wind_damage * (.12f + .5f * exposed))) {
            snag(key.child("break"), z, angle, reach * r.range(.15f, .5f), width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float start = lerpf(-.05f, .72f, level) + r.range(-.12f, .12f);
        float swoop = lerpf(1.02f, .40f, level) * r.range(.75f, 1.2f) + .35f * env.snow_load;
        float curl = lerpf(1.75f, .62f, level) * r.range(.8f, 1.2f) - .45f * env.snow_load;
        float sweep = r.range(-.3f, .3f);
        float hang = lerpf(1.f, .5f, level) * r.range(.75f, 1.2f);
        int steps = std::clamp(int(reach * 4), 3, 26);
        Vec3 p = tree.nodes[base].pos;
        int node = base;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float slope = start - swoop * smoothstep(0, .45f, t) + curl * smoothstep(.55f, 1, t);
            float yaw = sweep * t + b.range(-.09f, .09f);
            Vec3 d = normalize(axis + across * yaw + up * (slope + b.range(-.07f, .07f)));
            p += d * (reach / steps);
            float size = std::max(.003f, width * std::pow(1 - .94f * t, .85f));
            node = tree.add_node({p, size, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.05f, .85f, t) * (.76f + .24f * level);
            if (j == steps) {
                spray(joint, p - d * .1f, d, 1, 1);
                spray(joint.child("a"), p - d * .15f, d + across * .75f - up * .2f, .9f, 1);
                spray(joint.child("b"), p - d * .15f, d - across * .75f - up * .2f, .9f, 1);
            }
            float bare = reach > 1.6f ? .15f : .05f;
            if (t < bare) continue;
            if (b.chance(.34f)) spray(joint.child("dorsal"), p, d + across * b.range(-.8f, .8f) - up * .15f, .72f, light);
            float envelope = std::min(1.f, 1.42f * (1 - t) + .10f) * smoothstep(bare - .14f, bare + .22f, t);
            for (int k = 0; k < 2; ++k) {
                Seed branch = joint.child("side", k);
                Rng s(branch);
                if (s.chance(.16f)) continue;
                float hand = k ? 1.f : -1.f;
                float along = s.range(.4f, 1.0f);
                Vec3 v = normalize(across * hand + axis * along + up * (.35f * slope - s.range(.1f, .5f) * hang));
                float len = std::min(1.3f, reach * s.range(.24f, .42f)) * envelope;
                if (len < .28f) spray(branch, p, v - up * (.4f * hang), std::max(.45f, .42f + 1.2f * len), light, .7f);
                else lateral(branch, node, v, len, light, hang);
            }
            if (level < .45f || t < .5f || !b.chance(.10f * env.age)) continue;
            InstanceState s;
            s.tint_scale = Vec3(b.range(.7f, 1.1f));
            out.instances[cone_id].add(upright(p + up * (size + .008f), up + d * .2f, j * golden, 1.1f), s);
        }
    }

    void canopy() {
        float span = height - crown;
        float z = crown, z_end = std::min(height - .45f, top - .08f);
        float power = 1;
        for (int i = 0; z < z_end; ++i) {
            // Redcedar has no whorls: single boughs follow a loose spiral.
            Seed key = seed.child("bough", i);
            Rng r(key);
            float t = (z - crown) / span;
            float a = phase + i * golden + r.range(-.45f, .45f);
            power = lerpf(power, r.range(.50f, 1.32f), .55f);
            float shape = std::pow(1 - t, .86f) * (.78f + .22f * smoothstep(0, .16f, t));
            float reach = 1.18f * spread * shape * power * r.range(.76f, 1.16f) * (1 + .09f * std::cos(a - phase));
            // Stop the J above ground however long the bough grows.
            reach = std::min(reach, 1.9f * z);
            bough(key, z, a, std::max(.24f, reach));
            z += r.range(.08f, .21f) * (1 - .40f * t);
        }
        if (top > .97f * height) {
            // The leader is slender and nods away from the wind.
            Vec3 tip = pith(top), nod = radial(phase);
            spray(seed.child("leader"), tip - up * .25f, up + nod * .5f, .8f, 1, 1);
            for (int j = 0; j < 9; ++j)
                spray(seed.child("spire", j), tip - up * (.1f + .07f * j), up * .5f + radial(j * golden), .5f + .05f * j, 1);
        }
        int stubs = int(crown * (2 + 1.4f * env.age));
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs;
            float reach = .1f + 1.9f * std::pow(t, 1.3f) * r.uniform();
            reach *= std::min(1.f, height / 25);
            float width = r.range(.008f, .017f) + .006f * reach;
            snag(key, crown * (.28f + .85f * t), phase + j * golden, reach, width);
        }
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .5f * height;
        h.preferred_camera_dist = 1.45f * height;
        h.slope_deg = 2;
        // Litter has to sit exactly on the patch, whose relief has a seed of
        // its own, so only the shared slope plane is used.
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::PineDuffLitter);
        h.accent_radius = .7f * spread;
        h.grass_density = .8f;
        rocks(10, 1.1f * spread);
        windfall(190, 1.25f * spread);
        Prototype cast;
        cast.name = "Shed sprays";
        auto fallen = strands("Shed branchlets", straw, litter);
        auto strips = strands("Shredded bast", bark, litter);
        for (int i = 0; i < 26; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .19f;
            Vec3 p{xy.x, xy.y, r.range(.001f, .008f)};
            float a = r.uniform() * kTwoPi, tint = r.range(-.95f, .5f);
            Vec3 d = radial(a), y = cross(up, d);
            if (i < 5) {
                float len = r.range(.05f, .16f);
                strips.add_strand({p, p + d * (.5f * len) + up * .006f, p + d * len + y * .012f}, {.0016f, .0026f, .0005f}, tint);
                continue;
            }
            float len = r.range(.035f, .085f);
            fallen.add_strand({p, p + d * len}, {.0014f, .0008f}, tint);
            for (int k = 0; k < 9; ++k) {
                float t = (k + .5f) / 9;
                Vec3 q = p + d * (t * len);
                fallen.add_strand({q, q + (d * .9f + y * (k % 2 ? 1.f : -1.f)) * (.3f * len * (1.1f - t))}, {.0013f, .0007f}, tint);
            }
        }
        cast.curves.push_back(std::move(fallen));
        cast.curves.push_back(std::move(strips));
        drift(prototype(std::move(cast)), 3400, 1.45f * spread);
        ferns(int(24 + 18 * env.moisture), radius + 1.2f, 1.4f * spread);
        tufts(420, .5f * spread, 1.8f * spread);
    }

    void grow() {
        sprays();
        cone();
        if (env.snow_load > 0) snow_pad();
        stem_axis();
        root_fan(8);
        canopy();
        bole(320);
        peel(int(900 * (.4f + env.weathering)), {.012f, .038f}, {.18f, .95f}, .028f, .35f * height);
        branch_meshes();
        floor();
        finish();
    }

    // Loose bark: thin curved laminae seated on the bole along their upper
    // edge, lifting away towards the lower one.
    void peel(int count, Vec2 width, Vec2 length_range, float lift, float z_max) {
        Mesh m;
        m.name = "Loose bark";
        m.default_material = bark;
        m.default_part = stem;
        m.double_sided = true;
        m.albedo_blend = .9f;
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("peel", i));
            float a = r.uniform() * kTwoPi;
            float z = .1f + z_max * std::pow(r.uniform(), 1.35f);
            float size = std::min(1.f, girth(z) / radius + .15f);
            float half = .5f * r.range(width.x, width.y) * size, len = r.range(length_range.x, length_range.y);
            float gap = lift * r.range(.3f, 1.2f), skew = r.range(-.05f, .05f) * len, curl = r.range(-.3f, .5f);
            float tone = r.range(.75f, 1.3f);
            bool torn_up = r.chance(.2f);
            for (int j = 0; j <= 4; ++j) {
                float t = j / 4.f;
                float h = z + len * (torn_up ? t : -t);
                Skin s;
                Vec3 q = surface(a + skew * t / radius, std::max(.03f, h), s);
                Vec3 n = normalize(Vec3{q.x, q.y, 0} - Vec3{pith(h).x, pith(h).y, 0});
                Vec3 side = cross(up, n);
                float w = half * (1 - .55f * t * t) * r.range(.8f, 1.15f);
                Vec3 c = q + n * (.002f + gap * t * t);
                for (int k = 0; k < 3; ++k) {
                    uint32_t v = m.positions.size();
                    m.positions.push_back(c + side * ((k - 1) * w) + n * (k == 1 ? 0 : -curl * w * .6f));
                    m.vertex_albedo.emplace_back(s.rgb * tone * (k == 1 ? 1.f : .86f), s.nir);
                    SurfaceAttrs q_attr;
                    q_attr.height_above_ground = std::max(0.f, h);
                    q_attr.sky_exposure = .5f;
                    q_attr.wear = .1f * env.weathering;
                    m.attrs.push_back(q_attr);
                    if (j && k) m.indices.insert(m.indices.end(), {v - 4, v - 3, v, v - 4, v, v - 1});
                }
            }
        }
        geom_ops::compute_normals(m);
        store(std::move(m));
    }

    uint32_t prototype(Prototype p) {
        for (auto& c : p.curves) {
            c.indices.shrink_to_fit();
            c.vertices.shrink_to_fit();
            c.vertex_tints.shrink_to_fit();
            c.vertex_v.shrink_to_fit();
        }
        for (auto& m : p.meshes) trim(m);
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    // Shading works in object space here, so the UV and tangent buffers left
    // over from tessellation are dead weight.
    static void trim(Mesh& m) {
        m.tangents.clear();
        m.uvs.clear();
        m.tangents.shrink_to_fit();
        m.uvs.shrink_to_fit();
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.vertex_albedo.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        m.face_parts.shrink_to_fit();
    }

    void store(Mesh m) {
        trim(m);
        out.meshes.push_back(std::move(m));
    }

    Vec3 pith(float z) const {
        float t = std::max(z, 0.f) / height;
        Vec3 bend = cross(up, normalize(lean));
        float sway = .0045f * height * std::sin(t * 7 + phase) + .0016f * height * std::sin(t * 19 + phase);
        return up * z + lean * (t * (.55f + .45f * t)) + bend * (sway * t);
    }

    float girth(float z) const {
        float t = saturate(std::max(z, 0.f) / height);
        float form = std::pow((1 - t) / (1 - 1.37f / height), taper);
        return std::max(.008f, radius * form * (1 + butt_swell * std::exp(-2.6f * std::max(z, 0.f))));
    }

    int at_height(float z) const {
        auto it = std::lower_bound(tree.nodes.begin(), tree.nodes.begin() + leader, z,
                                   [](const auto& n, float h) { return n.pos.z < h; });
        return int(it - tree.nodes.begin());
    }

    void stem_axis() {
        for (float z = -.65f;;) {
            float t = saturate(z / height);
            leader = tree.add_node({pith(z), girth(z), int(tree.nodes.size()) - 1, bark, stem, 0, env.age * (1 - t)});
            if (z >= top) break;
            z = std::min(top, z + (z < 3 ? .15f : .24f));
        }
    }

    // Lateral roots leave the bole along the buttress lobes, then dive. Their
    // ends stay buried, so a sloping site never exposes a cut face.
    void root_fan(int count) {
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("buttress", i));
            float angle = phase + (i + r.range(-.27f, .27f)) * kTwoPi / count;
            float width = r.range(.20f, .33f);
            buttress.push_back({angle, width, r.range(.55f, 1.2f)});
        }
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("lateral root", i));
            Vec3 d = radial(buttress[i].angle), side = cross(up, d);
            float reach = radius * r.range(2.6f, 4.3f) * (.8f + .2f * buttress[i].strength);
            float thick = radius * r.range(.21f, .31f) * buttress[i].strength;
            float sweep = r.range(-.32f, .32f);
            float wave = r.range(0, kTwoPi);
            int node = 0;
            for (int j = 0; j <= 9; ++j) {
                float t = j / 9.f;
                float dist = radius * .55f + reach * t;
                Vec3 p = d * dist + side * (reach * (sweep * t * t + .04f * std::sin(7 * t + wave)));
                p.z = radius * (.27f * std::exp(-3.4f * t) - .13f) - .30f * radius * t * t * t
                    + .025f * radius * std::sin(11 * t + wave);
                node = tree.add_node({p, thick * (1 - .82f * t), node, bark, roots, 1, env.age});
                if (j != 5) continue;
                Vec3 v = normalize(d + side * (i % 2 ? .95f : -.95f));
                int fork = node;
                for (int k = 1; k <= 3; ++k)
                    fork = tree.add_node({p + v * (reach * .13f * k) - up * (.05f * radius * k * k),
                                          thick * (.42f - .11f * k), fork, bark, roots, 2, env.age});
            }
        }
    }

    // Bole surface including the buttress lobes. The skin sample is returned
    // too, so loose bark can match the colour underneath it.
    Vec3 surface(float a, float z, Skin& s) const {
        float r = girth(z), low = std::max(z, 0.f) / radius;
        float flare = 0;
        for (const auto& b : buttress) {
            float off = std::remainder(a - b.angle + .09f * std::sin(3 * low + b.angle), kTwoPi) / b.width;
            flare += b.strength * std::exp(-off * off);
        }
        flare *= radius * flare_scale * std::exp(-low * flare_decay);
        s = skin(a, z, r);
        float noise = gradient_noise(radial(a) * 2.1f + up * (z * .31f));
        float soot = smoothstep(0, .3f, env.burn_severity * (.62f + .75f * noise) - z / (.5f * height));
        soot *= smoothstep(0, .12f, env.burn_severity);
        s.rgb = lerp(s.rgb, {.014f, .0105f, .009f}, soot);
        s.nir = lerpf(s.nir, .026f, soot);
        return pith(z) + radial(a) * std::max(.2f * r, r + flare + s.lift);
    }

    // Every ring has the same number of samples: grain must run up the stem
    // without the sideways jumps that a changing ring count introduces.
    void bole(int sides) {
        std::vector<float> levels;
        for (float z = -.65f; z < top - .02f; z += z < 2.4f ? .021f : z < 7 ? .047f : z < 15 ? .11f : .21f)
            levels.push_back(z);
        levels.push_back(top);
        Mesh m;
        m.name = "Bole";
        m.default_material = bark;
        m.default_part = stem;
        m.albedo_blend = .88f;
        size_t count = levels.size() * sides + 1;
        m.positions.reserve(count);
        m.attrs.reserve(count);
        m.vertex_albedo.reserve(count);
        Rng jag(seed.child("fracture"));
        float splinter = jag.uniform() * kTwoPi;
        for (float z : levels) {
            for (int i = 0; i < sides; ++i) {
                float a = i * kTwoPi / sides;
                Skin s;
                Vec3 p = surface(a, z, s);
                if (z == top && top < height * .97f)
                    p.z += girth(z) * (.7f * std::sin(5 * a + splinter) + .8f * gradient_noise(radial(a) * 9));
                m.positions.push_back(p);
                m.vertex_albedo.emplace_back(s.rgb, s.nir);
                SurfaceAttrs q;
                q.height_above_ground = std::max(0.f, z);
                q.ao = s.shade;
                q.curvature = .6f * (s.shade - .62f);
                q.sky_exposure = .34f + .3f * s.shade;
                q.drip_factor = .5f * (1 - s.shade);
                q.wear = env.weathering * (.05f + .4f * (1 - s.shade));
                q.moisture = env.moisture * .7f * (1 - smoothstep(.05f, 1.3f, z));
                m.attrs.push_back(q);
            }
        }
        uint32_t n = sides;
        for (uint32_t j = 0; j + 1 < levels.size(); ++j)
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t a = j * n + i, b = j * n + (i + 1) % n;
                m.indices.insert(m.indices.end(), {a, b, b + n, a, b + n, a + n});
            }
        uint32_t cap = m.positions.size(), rim = cap - n;
        m.positions.push_back(pith(top) + up * (.1f * girth(top)));
        m.vertex_albedo.push_back({.42f, .27f, .13f, .5f});
        m.attrs.emplace_back();
        for (uint32_t i = 0; i < n; ++i) m.indices.insert(m.indices.end(), {rim + i, rim + (i + 1) % n, cap});
        geom_ops::compute_normals(m);
        store(std::move(m));
    }

    // Roots and limbs are tessellated apart, because ring density follows the
    // thickest member of a graph.
    void branch_meshes() {
        TubeGraph graphs[2];
        std::vector<int> remap(tree.nodes.size());
        for (int i = leader + 1; i < int(tree.nodes.size()); ++i) {
            auto n = tree.nodes[i];
            auto& g = graphs[n.part == roots];
            if (n.parent <= leader) {
                auto base = n;
                base.pos = n.part == roots ? n.pos - radial(std::atan2(n.pos.y, n.pos.x)) * (.4f * radius)
                                           : tree.nodes[n.parent].pos;
                base.parent = -1;
                n.parent = g.add_node(base);
            } else {
                n.parent = remap[n.parent];
            }
            remap[i] = g.add_node(n);
        }
        for (int k = 0; k < 2; ++k) {
            TubeMeshOptions o;
            o.radial_segments_base = k ? 36 : 15;
            o.radial_segments_min = k ? 9 : 4;
            o.subdivisions_per_segment = k ? 6 : 1;
            o.bark_ridge_freq = k ? 13 : 6;
            o.bark_ridge_depth = .09f;
            o.branch_collar = k ? 0 : .22f;
            Mesh m = geom_ops::mesh_tube_graph(graphs[k], o, seed.child("wood", k));
            m.name = k ? "Lateral roots" : "Boughs and dead limbs";
            for (size_t i = 0; i < m.positions.size(); ++i) {
                Vec3 p = m.positions[i];
                auto& s = m.attrs[i];
                if (k) {
                    float g = fbm(p * 11, 4) - .35f * std::abs(gradient_noise(p * 23));
                    m.positions[i] += m.normals[i] * (.055f * g);
                    s.ao = saturate(.62f + g);
                    s.wear = env.weathering * (1 - s.ao);
                }
                s.height_above_ground = std::max(0.f, p.z);
                s.sky_exposure = saturate(.4f + m.normals[i].z * .5f);
                s.color_jitter = clampf(1.4f * gradient_noise(p * 3), -1, 1);
                s.moisture = env.moisture * (1 - smoothstep(0, .5f, p.z));
            }
            geom_ops::compute_normals(m);
            store(std::move(m));
        }
        tree.nodes.shrink_to_fit();
        out.skeletons.push_back(std::move(tree));
    }

    // A limb that died in the shade: it loses its fine wood first, then
    // weathers silver and snaps back towards the collar.
    void snag(Seed key, float z, float angle, float reach, float width) {
        Rng r(key);
        int base = std::min(leader - 1, at_height(z));
        Vec3 axis = radial(angle);
        Vec3 dir = normalize(axis + up * r.range(-.5f, .22f));
        Vec3 p = tree.nodes[base].pos + axis * (.92f * tree.nodes[base].radius);
        int node = tree.add_node({p, width * 1.25f, base, bark, dead, 1, 1});
        int steps = 2 + int(reach * 3.2f);
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            Vec3 wander = r.unit_sphere() * .2f;
            dir = normalize(dir + wander - up * .05f);
            p += dir * (reach / steps);
            float size = std::max(.0025f, width * (1 - .74f * t));
            bool bare = t > .3f || r.chance(env.weathering);
            node = tree.add_node({p, size, node, bare ? deadwood : bark, dead, 1, 1});
            if (reach < .5f || j == steps || !r.chance(.72f)) continue;
            Vec3 fork = normalize(dir * .8f + r.unit_sphere());
            float len = reach * r.range(.12f, .38f) * (1.1f - .6f * t);
            Vec3 mid = p + fork * (.5f * len);
            int twig = tree.add_node({mid, size * .42f, node, deadwood, dead, 2, 1});
            tree.add_node({mid + (fork - up * .25f) * (.5f * len), .0018f, twig, deadwood, dead, 2, 1});
        }
    }

    void snow_pad() {
        auto powder = out.custom_materials.get(mat_id(B::DefaultNeutral));
        powder.name = "Intercepted snow";
        powder.micro_detail = MicroDetailType::SnowSparkle;
        powder.reflectance = Spectrum12::from_rgb_and_nir({.84f, .89f, .94f}, .78f);
        powder.roughness = .92f;
        powder.moisture_darkening = .05f;
        powder.weathering_tint = {.68f, .71f, .77f};
        RockOptions o;
        o.material = out.custom_materials.register_material(powder);
        o.part = out.register_part("Intercepted snow", "tree.snow");
        o.subdivisions = 2;
        o.fracture_planes = 0;
        o.ridge_strength = .17f;
        o.flatten_bottom = .5f;
        Prototype p;
        p.name = "Snow pillow";
        p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("snow"), {.19f, .10f, .05f}, o));
        snow_id = prototype(std::move(p));
    }

    // Light is 0 against the bole and 1 at the crown surface. Shaded foliage
    // is darker and bluer; its near-infrared reflectance hardly changes.
    void spray(Seed key, Vec3 pos, Vec3 dir, float size, float light, float roll = .45f) {
        Rng r(key);
        float level = saturate((pos.z - crown) / (height - crown));
        float scorch = smoothstep(.05f, .6f, env.burn_severity * r.range(.85f, 1.2f) - .72f * level);
        if (r.chance(scorch * (.35f + .6f * env.burn_severity))) return;
        InstanceState s;
        s.instance_id = uint32_t(key.value);
        float sun = r.range(.76f, 1.18f) * (.56f + .36f * light + .14f * level);
        float warm = r.range(-.07f, .09f) + .05f * light;
        s.tint_scale = Vec3{1 + warm, 1, 1 - warm} * sun;
        s.nir_scale = .9f + .1f * light;
        s.moisture = .16f * env.moisture * (1 - light);
        s.snow = env.snow_load * light;
        if (r.chance(scorch)) {
            s.material_override = straw;
            s.scorch = .2f * scorch;
        }
        float tilt = r.range(-roll, roll);
        int variant = r.range_int(0, fronds - 1);
        float scale = size * r.range(.86f, 1.16f);
        out.instances[variant].add(planar(pos, dir, tilt, scale), s);
        if (env.snow_load <= 0 || !r.chance(.75f * env.snow_load * light)) return;
        Vec3 x = normalize(dir);
        if (std::abs(x.z) > .8f) return;
        float deep = r.range(.6f, 1.3f) * (.35f + env.snow_load);
        Vec3 y = normalize(cross(up, x));
        out.instances[snow_id].add(Mat4::from_basis(x * scale, y * scale, up * (scale * deep),
                                                    pos + x * (.2f * scale) + up * (.02f * scale)));
    }

    Vec3 ground(Vec3 p) const {
        p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed.child("ground"));
        return p;
    }

    void rocks(int count, float extent) {
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("stone", i);
            Rng r(key);
            float size = .07f + .30f * std::pow(r.uniform(), 2.4f);
            float dist = radius * 1.9f + extent * r.uniform();
            Vec3 p = ground(radial(r.uniform() * kTwoPi) * dist);
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_strength = .36f;
            o.material = r.chance(.3f + .6f * env.moisture) ? mat_id(B::SierraGraniteMossy) : mat_id(B::SierraGranite);
            o.part = stones;
            float ry = size * r.range(.6f, .95f);
            float rz = size * r.range(.42f, .7f);
            Mesh m = geom_ops::make_displaced_rock(key, {size, ry, rz}, o);
            float tint = r.range(-.95f, -.2f);
            for (size_t j = 0; j < m.positions.size(); ++j) {
                m.positions[j] += p - up * (.3f * rz);
                m.attrs[j].height_above_ground = std::max(0.f, m.positions[j].z - p.z);
                m.attrs[j].color_jitter = tint;
            }
            store(std::move(m));
        }
    }

    void windfall(int count, float extent) {
        auto sticks = strands("Windfall", deadwood, litter, Type::RoundBSpline);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("windfall", i));
            float dist = radius * 1.35f + extent * std::sqrt(r.uniform());
            Vec3 a = ground(radial(r.uniform() * kTwoPi) * dist);
            Vec3 d = radial(r.uniform() * kTwoPi);
            float len = .14f + .95f * std::pow(r.uniform(), 2.f);
            float bow = r.range(-.12f, .12f);
            Vec3 c = ground(a + d * len), b = ground(lerp(a, c, .5f) + cross(up, d) * (bow * len));
            float w = .0025f + .011f * len * r.uniform();
            sticks.add_strand({a + up * w, b + up * (w + .012f), c + up * w}, {w, w * .8f, w * .35f},
                              r.range(-.95f, .3f));
            if (!r.chance(.6f)) continue;
            Vec3 e = ground(b + d * (.24f * len) + cross(up, d) * (r.chance(.5f) ? .2f * len : -.2f * len));
            sticks.add_strand({b + up * (w + .01f), e + up * .006f}, {w * .5f, .0012f}, r.range(-.9f, .2f));
        }
        out.curves.push_back(std::move(sticks));
    }

    // Litter thickens towards the bole and breaks up with the drip line.
    void drift(uint32_t id, int count, float extent) {
        Vec3 o = ground({}), nx = ground(forward) - o, ny = ground(sideways) - o;
        Vec3 n = normalize(cross(nx, ny));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("drift", i));
            float dist = radius * .9f + extent * std::pow(r.uniform(), .8f);
            Vec3 p = ground(radial(r.uniform() * kTwoPi) * dist);
            float patch = .5f + 1.1f * gradient_noise(p * .8f) - .55f * smoothstep(.45f, 1.f, dist / extent);
            if (!r.chance(patch)) continue;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.4f, 1.05f));
            s.moisture = .3f * env.moisture;
            s.snow = env.snow_load;
            s.scorch = .8f * env.burn_severity;
            float roll = r.uniform() * kTwoPi;
            out.instances[id].add(upright(p, n, roll, r.range(.7f, 1.25f)), s);
        }
    }

    void fallen_cones(int count, float extent, float half_width) {
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("spent cone", i));
            float dist = radius * 1.7f + extent * std::sqrt(r.uniform());
            Vec3 p = ground(radial(r.uniform() * kTwoPi) * dist);
            float pitch = r.range(-.12f, .1f);
            Vec3 axis = radial(r.uniform() * kTwoPi) + up * pitch;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.45f, 1.0f));
            float scale = r.range(.75f, 1.12f);
            float roll = r.uniform() * kTwoPi;
            out.instances[cone_id].add(upright(p + up * (.7f * half_width * scale), axis, roll, scale), s);
        }
    }

    // Tufted sedge and bunchgrass where light reaches the floor.
    void tufts(int count, float inner, float outer) {
        Prototype p;
        p.name = "Forest bunchgrass";
        p.curves.push_back(strands("Blades", mat_id(B::LiveGrass), grass));
        p.curves.push_back(strands("Cured blades", mat_id(B::DryGrass), grass));
        float cured = .25f + .5f * smoothstep(.45f, .8f, env.season) - .2f * env.moisture;
        for (int i = 0; i < 130; ++i) {
            Rng r(seed.child("blade", i));
            Vec3 d = radial(i * golden);
            float arch = r.uniform();
            Vec3 foot = d * (.05f * arch) - up * .02f;
            float h = r.range(.14f, .33f);
            Vec3 bow = (d * arch + Vec3{.12f, .06f, 0}) * (.8f * h);
            auto& set = p.curves[r.chance(cured + .3f * arch)];
            set.add_strand({foot, foot + up * (.58f * h) + bow * .2f, foot + up * ((.88f - .22f * arch) * h) + bow * .6f,
                            foot + up * ((1 - .62f * arch) * h) + bow},
                           {.0017f, .0016f, .0011f, .00012f}, r.range(-.85f, .6f));
        }
        uint32_t id = prototype(std::move(p));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("tuft", i));
            float dist = lerpf(inner, outer, std::pow(r.uniform(), .85f));
            Vec3 q = ground(radial(r.uniform() * kTwoPi) * dist);
            float patch = gradient_noise(q * .6f + up * 5);
            float fade = smoothstep(.6f, 1.f, dist / outer);
            if (!r.chance(.45f + 1.3f * patch - .4f * fade) || r.chance(env.burn_severity)) continue;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.55f, 1.1f));
            s.snow = env.snow_load;
            float size = r.range(.3f, 1.f) * (1 - .45f * fade);
            out.instances[id].add(upright(q, up, r.uniform() * kTwoPi, size), s);
        }
    }

    void finish() {
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        out.estimated_mass_kg = 1.18 * wood_density * kPi * radius * radius * height * .37;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
    // Once-pinnate fronds: each pinna is a folded, tapering blade.
    void ferns(int crowns, float inner, float outer) {
        uint32_t first = 0;
        for (int v = 0; v < 3; ++v) {
            Prototype p;
            p.name = "Sword fern frond";
            Mesh m;
            m.default_material = fern_leaf;
            m.default_part = grass;
            m.double_sided = true;
            float lift = .55f + .3f * v;
            auto rachis = [&](float t) {
                return Vec3{.74f * t * (.62f + .38f * t), .03f * std::sin(5 * t), t * (1.35f - (1.62f - .5f * lift) * t)};
            };
            auto stalk = strands("Rachis", fern_leaf, grass, Type::RoundBSpline);
            std::vector<Vec3> line;
            std::vector<float> widths;
            for (int i = 0; i <= 12; ++i) {
                line.push_back(rachis(i / 12.f));
                widths.push_back(.0038f - .00026f * i);
            }
            stalk.add_strand(line, widths);
            for (int i = 0; i < 76; ++i) {
                Rng r(seed.child("pinna", 100 * v + i));
                float t = .15f + .85f * (i + .5f * r.uniform()) / 76;
                Vec3 x = normalize(rachis(t + .01f) - rachis(t));
                Vec3 y = normalize(cross(up, x)) * (i % 2 ? 1.f : -1.f);
                Vec3 n = normalize(cross(x, y)) * (i % 2 ? 1.f : -1.f);
                float len = r.range(.06f, .088f) * (1 - .86f * t * t * t * t);
                Vec3 d = normalize(y + x * (.25f + .5f * t) + n * r.range(-.3f, .2f)) * len;
                float w = .0082f * (1 - .55f * t * t);
                uint32_t b = m.positions.size();
                Vec3 f = rachis(t);
                m.positions.insert(m.positions.end(),
                    {f - x * (.5f * w), f + n * .001f, f + x * w, f + d * .5f - x * w, f + d * .5f + n * .003f,
                     f + d * .5f + x * (.8f * w), f + d - n * .004f});
                for (uint32_t k : {0, 3, 1, 1, 3, 4, 1, 4, 2, 2, 4, 5, 3, 6, 4, 4, 6, 5}) m.indices.push_back(b + k);
                SurfaceAttrs a;
                a.color_jitter = r.range(-.7f, .5f);
                m.attrs.resize(m.positions.size(), a);
            }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(stalk));
            uint32_t id = prototype(std::move(p));
            if (!v) first = id;
        }
        for (int i = 0; i < crowns; ++i) {
            Seed key = seed.child("fern", i);
            Rng r(key);
            float dist = lerpf(inner, outer, std::sqrt(r.uniform()));
            Vec3 base = radial(r.uniform() * kTwoPi) * dist;
            float size = r.range(.55f, 1.2f) * (.85f + .3f * env.moisture);
            if (r.chance(.9f * env.burn_severity)) continue;
            int count = r.range_int(11, 22);
            for (int j = 0; j < count; ++j) {
                Rng f(key.child("frond", j));
                Vec3 d = radial(j * golden + f.range(-.2f, .2f));
                InstanceState s;
                s.tint_scale = Vec3{.9f, .95f, .8f} * f.range(.35f, .8f);
                s.snow = env.snow_load;
                float roll = f.range(-.35f, .35f);
                float scale = size * f.range(.6f, 1.15f);
                out.instances[first + j % 3].add(planar(ground(base + d * .03f) - up * .01f, d, roll, scale), s);
            }
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "western_redcedar";
    out.category = "vegetation.tree";
    Redcedar(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("western_redcedar", "vegetation.tree", "Western redcedar (Thuja plicata)", generate)
