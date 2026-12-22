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

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

CurveSet strands(const char* name, MaterialId material, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = material;
    c.part = part;
    return c;
}

// Local X runs along the shoot and local Z is its upper face, so a spray
// keeps facing the sky whichever way its bough points.
Mat4 planar(Vec3 p, Vec3 axis, float roll, float size) {
    Vec3 x = normalize(axis);
    Vec3 level = std::abs(x.z) > .999f ? Basis::from_normal(x).tangent : normalize(cross(up, x));
    Vec3 y = level * std::cos(roll) + cross(x, level) * std::sin(roll);
    return Mat4::from_basis(x * size, y * size, cross(x, y) * size, p);
}

// Local Z follows the axis. Used for cones, tufts and litter.
Mat4 upright(Vec3 p, Vec3 axis, float roll, float size) {
    Basis f = Basis::from_normal(axis);
    Vec3 x = f.to_world(radial(roll));
    return Mat4::from_basis(x * size, cross(f.normal, x) * size, f.normal * size, p);
}

constexpr int fronds = 9;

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
    float umbo;  // Thickness of the exposed boss at the end of a scale
};

struct ScaleTip {
    Vec3 pos, dir, out;
};

Mesh cone_scales(Seed key, const ConeShape& c, MaterialId material, PartId part, std::vector<ScaleTip>* tips = nullptr) {
    Mesh m = geom_ops::make_cylinder(.13f * c.width, .06f * c.width, .92f * c.length, 8, 1, material, part);
    m.double_sided = true;
    float reach = .52f * c.width / std::sin(c.gape);
    for (int i = 0; i < c.scales; ++i) {
        Rng r(key.child("scale", i));
        float t = (i + .5f) / c.scales;
        Vec3 x = radial(i * golden + r.range(-.05f, .05f)), y = cross(up, x);
        float bulge = std::max(.16f, std::pow(saturate(4 * t * (1 - t)), c.blunt) * (1.1f - .24f * t));
        float gape = c.gape * r.range(.88f, 1.12f) * (1.12f - .5f * t);
        float len = reach * bulge * r.range(.93f, 1.05f);
        float half = .5f * c.scale_width * (.45f + .55f * bulge) * r.range(.92f, 1.08f);
        float tint = r.range(-.6f, .5f);
        Vec3 d = x * std::sin(gape) + up * std::cos(gape), n = cross(d, y);
        Vec3 foot = up * (c.length * (.02f + .88f * t)) + x * (.05f * c.width);
        for (int j = 0; j <= 4; ++j) {
            float v = j / 4.f;
            for (int k = 0; k <= 4; ++k) {
                float u = (k - 2) * .5f;
                float ragged = j == 4 ? r.range(-.02f, .02f) : 0;
                float boss = c.umbo * smoothstep(.5f, .8f, v) * (1 - .8f * u * u);
                Vec3 p = foot + d * (len * (v * (1 - .17f * u * u * v) + ragged))
                       + y * (half * u * (.25f + .75f * std::sqrt(v)))
                       - n * (c.cup * len * (v * v - .35f * u * u * v) + boss);
                uint32_t q = m.positions.size();
                m.positions.push_back(p);
                SurfaceAttrs a;
                a.ao = .22f + .78f * v;
                a.color_jitter = clampf(tint - .35f + .6f * v, -1, 1);
                m.attrs.push_back(a);
                if (j && k) m.indices.insert(m.indices.end(), {q - 6, q - 5, q, q - 6, q, q - 1});
            }
        }
        if (tips) tips->push_back({foot + d * (.92f * len) - n * (c.cup * len + c.umbo), d, -n});
    }
    m.uvs.clear();
    m.tangents.clear();
    geom_ops::compute_normals(m);
    return m;
}

struct Loblolly {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Plated bole", "tree.trunk");
    PartId roots = out.register_part("Lateral roots", "tree.root");
    PartId limbs = out.register_part("Ascending limbs", "tree.branch");
    PartId dead = out.register_part("Self-pruned stubs", "tree.deadwood");
    PartId twig = out.register_part("Shoots", "tree.twig");
    PartId foliage = out.register_part("Three-needle fascicles", "tree.foliage");
    PartId cones = out.register_part("Prickly seed cones", "tree.cone");
    PartId litter = out.register_part("Pine straw and windfall", "ground.litter");
    PartId grass = out.register_part("Bluestem", "ground.understory");
    MaterialId bark, limb_bark, deadwood, shoot_wood, mature, flush, straw, scales, spine;
    std::vector<Root> buttress;
    float height, top, radius, crown, spread, phase, density, fruit;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0, snow_id = 0;

    static constexpr float taper = .60f, butt_swell = .14f, flare_scale = .22f, flare_decay = 1.7f;
    static constexpr float sway_low = .0045f, sway_high = .0016f, root_depth = .6f, root_reach = 3.f;
    static constexpr float wood_density = 470;
    static constexpr int limb_sides = 14;

    Loblolly(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(26.f, 30.5f) * (.72f + .43f * env.age)), 5, 48);
        float girth_ratio = r.range(.0200f, .0228f) * (.7f + .45f * env.age);
        radius = .5f * clampf(params.get_float("dbh", height * girth_ratio), .07f, 1.4f);
        float ratio = params.get_float("crown_ratio", r.range(.55f, .60f) - .14f * env.age);
        crown = height * (1 - clampf(ratio, .2f, .9f));
        spread = params.get_float("crown_radius", height * r.range(.205f, .228f));
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        fruit = clampf(params.get_float("cone_crop", 1), 0, 3);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * (height * (r.range(.008f, .022f) + .06f * env.wind_damage));
        top = height * (env.wind_damage > .7f ? 1 - .5f * (env.wind_damage - .35f) * (1 - crown / height) : 1);
        tree.name = "Pinus taeda";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Loblolly plates";
        m.reflectance = Spectrum12::from_rgb_and_nir({.142f, .082f, .055f}, .229f);
        m.weathering_tint = {.070f, .050f, .039f};
        m.roughness = .92f;
        m.coat_roughness = .65f;
        m.bump_scale = 54;
        m.bump_strength = 1.05f;
        m.density_kg_m3 = 330;
        bark = lib.register_material(m);
        m.name = "Loblolly limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .080f, .052f}, .225f);
        limb_bark = lib.register_material(m);
        m.name = "Loblolly shoots";
        m.reflectance = Spectrum12::from_rgb_and_nir({.142f, .090f, .045f}, .27f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Weathered branchwood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.150f, .127f, .103f}, .27f);
        deadwood = lib.register_material(m);

        // PITA leaf optics from the species index. A thin cuticle without
        // heavy wax keeps blue low, hence the yellow cast against other pines.
        Spectrum12 leaf{{.04089f, .04343f, .04518f, .0972f, .12853f, .07673f, .05553f, .04013f, .30832f, .49866f,
                         .50416f, .48805f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00004f, .00012f, .00197f, .0520f, .0776f, .0339f, .0159f, .0014f, .2598f, .38404f, .37896f,
                            .37993f}};
        m.roughness = .47f;
        m.coat_weight = .17f;
        m.coat_roughness = .30f;
        m.weathering_tint = {.046f, .052f, .024f};
        auto needles = [&](const char* name, float gain, Vec3 hue) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i) {
                float tint = i < 3 ? hue.z : i < 5 ? hue.y : hue.x;
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain * tint : 1);
            }
            return lib.register_material(m);
        };
        mature = needles("Loblolly needles", .70f, {1.10f, 1.02f, .62f});
        float spring = 1 - smoothstep(.04f, .22f, std::abs(env.season - .4f));
        flush = needles("Loblolly current growth", .90f + .26f * spring, {1.14f, 1.04f, .58f});
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Pine straw";
        m.reflectance = Spectrum12::from_rgb_and_nir({.225f, .121f, .052f}, .44f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Loblolly cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir({.172f, .102f, .056f}, .34f);
        m.bump_scale = 150;
        m.bump_strength = .25f;
        scales = lib.register_material(m);
        m.name = "Umbo prickles";
        m.reflectance = Spectrum12::from_rgb_and_nir({.24f, .165f, .098f}, .4f);
        spine = lib.register_material(m);
    }

    // Three long stiff needles to a sheath, in a brush that surrounds the
    // shoot. They fall in their second autumn, so limbs are bare behind.
    void tuft(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, float old) const {
        Rng r(key);
        Vec3 wander = r.unit_sphere() * .12f;
        Vec3 bend = wander + up * r.range(.10f, .40f);
        auto at = [&](float t) { return foot + (dir + bend * t) * (t * len); };
        p.curves[0].add_strand({foot, at(.35f), at(.7f), at(1)}, {.0062f, .0055f, .0048f, .0038f}, r.range(-.6f, .4f));
        p.curves[4].add_strand({at(1), at(1) + dir * .009f, at(1) + dir * .021f}, {.0036f, .0050f, .0008f}, .4f);
        Basis f = Basis::from_normal(normalize(dir + bend * .5f));
        int count = int(len * r.range(410, 520) * density);
        float turn = r.uniform() * kTwoPi;
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("fascicle", i));
            float t = .04f + .96f * (i + b.uniform()) / count;
            Vec3 side = f.to_world(radial(turn + i * golden + b.range(-.22f, .22f)));
            float open = 1.30f - .72f * t - .20f * smoothstep(.8f, 1, t) + b.range(-.24f, .24f);
            Vec3 d = f.normal * std::cos(open) + side * std::sin(open);
            Vec3 q = at(t) + side * .004f, sheath = q + d * b.range(.012f, .020f);
            float size = b.range(.138f, .205f) * (1 - .20f * smoothstep(.85f, 1, t));
            float w = b.range(.00070f, .00092f);
            Basis g = Basis::from_normal(d);
            float roll = b.uniform() * kTwoPi, tint = b.range(-.7f, .5f) + .25f * t;
            float limp = b.range(.04f, .24f);
            p.curves[4].add_strand({q, lerp(q, sheath, .5f), sheath}, {.0010f, .0012f, .0008f}, b.range(-.6f, .2f));
            bool dry = b.chance(old * (.07f + .34f * smoothstep(.62f, .80f, env.season)) * (1 - t) * (1.35f - env.moisture));
            auto& set = p.curves[dry ? 3 : t > .45f + .4f * old ? 2 : 1];
            for (int k = 0; k < 3; ++k) {
                Vec3 splay = g.to_world(radial(roll + k * kTwoPi / 3));
                float fan = b.range(.05f, .19f);
                auto point = [&](float u) {
                    return sheath + d * (u * size) + splay * (size * fan * u * (.4f + .6f * u)) - up * (limp * size * u * u);
                };
                set.add_strand({sheath, point(.36f), point(.7f), point(1)}, {w, w, w * .85f, .0001f}, tint + b.range(-.1f, .1f));
            }
        }
    }

    // Stout, sparsely forked limb ends. Each finger carries one large
    // pompom and sky shows between them.
    void sprays() {
        for (int v = 0; v < fronds; ++v) {
            Prototype p;
            p.name = "Terminal cluster " + std::to_string(v);
            p.curves.push_back(strands("Shoot axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Second-year needles", mature, foliage));
            p.curves.push_back(strands("Current needles", flush, foliage));
            p.curves.push_back(strands("Senescent needles", straw, foliage));
            p.curves.push_back(strands("Buds and sheaths", scales, twig, Type::RoundBSpline));
            Seed key = seed.child("frond", v);
            Rng r(key);
            float len = r.range(.24f, .42f), lift = r.range(.05f, .35f), veer = r.range(-.2f, .2f);
            auto at = [&](float t) { return Vec3{t * len, veer * len * t * t, lift * len * t * t}; };
            p.curves[0].add_strand({{}, at(.35f), at(.7f), at(1)}, {.0100f, .0088f, .0076f, .0066f});
            Vec3 end = normalize(at(1) - at(.8f));
            tuft(p, key.child("apex"), at(1), normalize(end + up * .3f), r.range(.16f, .25f), .3f);
            int arms = r.range_int(2, 4);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .30f + .62f * (j + b.uniform()) / arms;
                float yaw = (j % 2 ? 1.f : -1.f) * b.range(.45f, 1.05f);
                Vec3 d = normalize(radial(yaw) + up * b.range(.05f, .85f));
                float reach = b.range(.08f, .20f);
                Vec3 q = at(t), e = q + d * reach + up * (.12f * reach);
                p.curves[0].add_strand({q, lerp(q, e, .5f), e}, {.0068f, .0063f, .0058f});
                tuft(p, arm, e, normalize(d + up * .3f), b.range(.13f, .21f), .7f * (1 - t));
            }
            prototype(std::move(p));
        }
    }

    // Sessile, ovoid-conic, about as long as a hand is wide, every scale
    // armed with a stout reflexed prickle.
    void cone() {
        ConeShape c{.098f, .070f, .021f, lerpf(.62f, 1.05f, env.age), .10f, 88, .55f, .0028f};
        Prototype p;
        p.name = "Prickly ovoid cone";
        std::vector<ScaleTip> tips;
        p.meshes.push_back(cone_scales(seed.child("cone"), c, scales, cones, &tips));
        auto prickles = strands("Umbo prickles", spine, cones, Type::RoundBSpline);
        for (size_t i = 0; i < tips.size(); ++i) {
            Rng r(seed.child("prickle", i));
            const auto& t = tips[i];
            Vec3 hook = normalize(t.out + t.dir * r.range(-.35f, .25f));
            float len = r.range(.0045f, .0065f);
            prickles.add_strand({t.pos - hook * .001f, t.pos + hook * (.5f * len), t.pos + hook * len}, {.0014f, .0008f, .0001f},
                                r.range(-.4f, .5f));
        }
        p.curves.push_back(std::move(prickles));
        cone_id = prototype(std::move(p));
    }

    // Big oblong plates, each a stack of papery laminae with stepped edges,
    // parted by furrows that show the darker, redder inner bark.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * std::min(radius, .9f) + up * z + Vec3{3.7f, 6.1f, phase};
        float old = (1 - smoothstep(.18f, .80f, z / height)) * (.48f + .74f * env.age);
        float warp = gradient_noise(q * Vec3{4.6f, 4.6f, 1.5f});
        float fine = fbm(q * Vec3{34, 34, 17}, 3);
        Vec2 cell = worley_noise(q * Vec3{8.4f, 8.4f, 2.05f} + Vec3(.85f * warp + .10f * fine));
        float gap = cell.y - cell.x;
        float plate = smoothstep(.015f, .16f + .10f * warp, gap);
        // Laminae peel in terraces towards the middle of the plate.
        float dome = saturate(gap * 1.7f + .22f * gradient_noise(q * Vec3{13, 13, 6}));
        float layers = dome * 4.f, tread = std::floor(layers);
        float terrace = (tread + smoothstep(.70f, 1.f, layers - tread)) / 4.f;
        Vec2 flake = worley_noise(q * Vec3{25, 25, 14} + Vec3(.5f * fine));
        float chip = 1 - smoothstep(.01f, .10f, flake.y - flake.x);
        float shade = saturate(.05f + .66f * plate + .30f * terrace * plate - .18f * chip * plate + .20f * fine);
        Vec3 face = lerp({.176f, .088f, .052f}, {.146f, .096f, .073f}, saturate(.5f + 1.2f * warp + .7f * fine));
        face = lerp(face, {.205f, .125f, .080f}, .5f * smoothstep(.2f, .8f, layers - tread) * terrace);
        Vec3 rgb = lerp({.024f, .012f, .008f}, face, smoothstep(.10f, .72f, shade));
        float grey = smoothstep(.74f, 1.f, shade + .25f * warp) * .42f * env.weathering;
        rgb = lerp(rgb, {.140f, .112f, .094f}, grey);
        // Higher up the plates thin to orange-brown papery flakes.
        Vec3 papery = Vec3{.158f, .088f, .050f} * (1 + .5f * fine - .35f * chip);
        float plated = smoothstep(.08f, .40f, old);
        rgb = lerp(papery, rgb, plated);
        float depth = std::min(.034f, .11f * r) * old + .0015f;
        return {depth * (.78f * plate + .50f * terrace * plate - .72f + .24f * fine - .16f * chip), rgb,
                .085f + .165f * shade, lerpf(.72f, shade, plated)};
    }

    void lateral(Seed key, int parent, Vec3 dir, float reach, float light) {
        Rng r(key);
        Vec3 p = tree.nodes[parent].pos;
        float width = std::min(.62f * tree.nodes[parent].radius, .008f + .011f * reach);
        float lift = r.range(.20f, .70f) - .34f * env.snow_load;
        int steps = std::clamp(int(reach * 3.f + 1), 2, 7);
        int node = parent;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            Vec3 wander = b.unit_sphere() * .26f;
            dir = normalize(dir + wander + up * (lift * t - .09f));
            p += dir * (reach / steps);
            node = tree.add_node({p, std::max(.0062f, lerpf(width, .0062f, t)), node, limb_bark, limbs, 2, 1 - .8f * t});
            Vec3 across = normalize(cross(up, dir));
            if (j == steps) {
                spray(joint, p - dir * .05f, dir + up * .2f, 1, light, .8f);
                spray(joint.child("twin"), p - dir * .12f, dir + across * b.range(-.9f, .9f) + up * .35f, .9f, light, .8f);
            }
            if (t < .42f || b.chance(.30f)) continue;
            float hand = j % 2 ? 1.f : -1.f, pitch = b.range(-.10f, .60f);
            spray(joint.child("side"), p, dir * .8f + across * hand + up * pitch, b.range(.78f, 1.02f), light, .8f);
        }
    }

    // Upper limbs climb steeply; lower ones have been bent level by their
    // own weight. All turn their ends up to the light.
    void bough(Seed key, float z, float angle, float reach) {
        Rng r(key);
        float level = saturate((z - crown) / (height - crown));
        int base = std::min(leader - 1, at_height(z));
        float width = std::min(.52f * tree.nodes[base].radius, .013f + .0165f * reach);
        float exposed = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.06f + env.wind_damage * (.12f + .5f * exposed))) {
            snag(key.child("break"), z, angle, reach * r.range(.14f, .45f), width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float rise = lerpf(-.10f, 1.0f, std::pow(level, 1.5f)) + r.range(-.16f, .18f) - .22f * env.snow_load;
        float curl = r.range(.35f, .95f) * (1 - .6f * level);
        float bow = r.range(-.55f, .55f), wave = r.uniform() * kTwoPi;
        int steps = std::clamp(int(reach * 2.6f + 1), 3, 18);
        Vec3 p = tree.nodes[base].pos;
        int node = base;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float slope = rise + curl * t * t;
            float yaw = bow * (t - .3f) + .20f * std::sin(5 * t + wave) + b.range(-.14f, .14f);
            Vec3 d = normalize(axis + across * yaw + up * (slope + b.range(-.15f, .15f)));
            p += d * (reach / steps);
            float size = std::max(.0075f, width * std::pow(1 - .9f * t, .8f));
            node = tree.add_node({p, size, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.1f, .85f, t) * (.75f + .25f * level);
            Vec3 side = normalize(cross(up, d));
            if (j == steps) {
                spray(joint, p - d * .06f, d + up * .15f, 1.05f, 1, .8f);
                spray(joint.child("a"), p - d * .14f, d + side * .8f + up * .3f, .95f, 1, .8f);
                spray(joint.child("b"), p - d * .14f, d - side * .8f + up * .3f, .95f, 1, .8f);
            }
            if (t > .35f && b.chance(.20f * fruit * env.age)) seat_cones(joint.child("cones"), p, d);
            float bare = reach > 1.5f ? lerpf(.42f, .10f, level) : .12f;
            if (t < bare) continue;
            for (int k = 0; k < 2; ++k) {
                Seed branch = joint.child("side", k);
                Rng s(branch);
                if (s.chance(.26f)) continue;
                float hand = k ? 1.f : -1.f;
                float along = s.range(.45f, 1.3f);
                Vec3 v = normalize(side * hand + d * along + up * (.35f * slope + s.range(-.25f, .40f)));
                float len = std::min(1.7f, reach * s.range(.28f, .50f)) * (1.25f - .85f * t);
                if (len < .36f) spray(branch, p, v, s.range(.8f, 1.05f), light, .8f);
                else lateral(branch, node, v, len, light);
            }
            if (b.chance(.42f)) spray(joint.child("dorsal"), p, d + up * b.range(.5f, 1.3f), .95f, light, .8f);
        }
    }

    // Opened cones stay on for years, stuck directly to the older wood.
    void seat_cones(Seed key, Vec3 p, Vec3 dir) {
        Rng r(key);
        int count = r.range_int(1, 3);
        float start = r.uniform() * kTwoPi;
        for (int i = 0; i < count; ++i) {
            Vec3 axis = normalize(radial(start + i * 2.1f) - dir * .35f - up * r.range(-.1f, .7f));
            float tone = r.range(.62f, 1.08f);
            InstanceState s;
            s.tint_scale = Vec3{1, r.range(.94f, 1.08f), 1.04f} * tone;
            float roll = r.uniform() * kTwoPi;
            out.instances[cone_id].add(upright(p + axis * .012f, axis, roll, r.range(.8f, 1.12f)), s);
        }
    }

    void canopy() {
        float span = height - crown;
        float z = crown, z_end = std::min(height - .5f, top - .1f);
        for (int i = 0; z < z_end; ++i) {
            Seed key = seed.child("whorl", i);
            Rng r(key);
            float t = (z - crown) / span;
            int count = r.range_int(t < .1f ? 1 : 2, 4);
            float start = r.uniform() * kTwoPi;
            float power = r.range(.70f, 1.12f);
            for (int j = 0; j < count; ++j) {
                Seed limb = key.child("limb", j);
                Rng b(limb);
                float a = start + j * kTwoPi / count + b.range(-.5f, .5f);
                // A rounded head: widest just below the middle, blunt on top.
                float off = (t - .36f) / (t < .36f ? .62f : .74f);
                float shape = std::sqrt(std::max(.06f, 1 - off * off));
                float reach = spread * shape * power * b.range(.62f, 1.14f) * (1 + .16f * std::cos(a - phase));
                // Reach is measured along the limb, so a steep one has to be
                // longer, but none may overtop the leader.
                reach = std::min(reach * (1.12f + .32f * t), .9f + 1.05f * (height - z));
                bough(limb, std::min(z_end, z + b.range(-.2f, .2f)), a, std::max(.7f, reach));
            }
            z += r.range(.50f, .86f) * (1 - .30f * t) * std::min(1.f, height / 22);
        }
        if (top > .97f * height) {
            Vec3 tip = pith(top);
            spray(seed.child("leader"), tip - up * .2f, up + radial(phase) * .15f, 1, 1, 3);
            for (int j = 0; j < 14; ++j)
                spray(seed.child("spire", j), tip - up * (.1f + .13f * j), up * .7f + radial(j * golden), 1, 1, .8f);
        }
        // The bole cleans itself: only knots and a few recent dead limbs.
        int stubs = int(crown * (.9f + .5f * env.age));
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs;
            float reach = .05f + 1.9f * std::pow(t, 5.f) * r.uniform();
            float width = r.range(.011f, .022f) + .010f * reach;
            snag(key, crown * (.30f + .76f * t), phase + j * golden, reach, width);
        }
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .60f * height;
        h.preferred_camera_dist = 1.45f * height;
        h.slope_deg = 2;
        // Litter has to sit exactly on the patch, whose relief has a seed of
        // its own, so only the shared slope plane is used.
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::PineDuffLitter);
        h.accent_radius = 1.1f * spread;
        h.grass_density = 1.1f;
        windfall(190, 1.7f * spread);
        Prototype cast;
        cast.name = "Pine straw";
        auto fallen = strands("Shed fascicles", straw, litter);
        auto flakes = strands("Bark flakes", bark, litter);
        for (int i = 0; i < 72; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .23f;
            Vec3 p{xy.x, xy.y, r.range(0, .016f)};
            float a = r.uniform() * kTwoPi, len = r.range(.13f, .19f);
            float tint = r.range(-.95f, .6f);
            if (i < 9) {
                flakes.add_strand({p, p + radial(a) * (.2f * len) + up * .003f}, {.011f, .007f}, tint);
                continue;
            }
            for (int k = 0; k < 3; ++k) {
                Vec3 d = radial(a + k * .12f), bow = cross(up, d) * r.range(-.02f, .02f);
                fallen.add_strand({p, p + d * (.5f * len) + bow + up * .006f, p + d * len}, {.00095f, .0009f, .0003f}, tint);
            }
        }
        cast.curves.push_back(std::move(fallen));
        cast.curves.push_back(std::move(flakes));
        drift(prototype(std::move(cast)), 5600, 2.3f * spread);
        fallen_cones(int(95 * env.age * fruit), 1.3f * spread, .034f);
        tufts("Little bluestem", 640, .5f * spread, 3.1f * spread, .48f, .28f);
    }

    void grow() {
        sprays();
        cone();
        if (env.snow_load > 0) snow_pad({.19f, .12f, .05f});
        stem_axis();
        root_fan(6);
        canopy();
        bole(256, .018f);
        branch_meshes();
        floor();
        finish();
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
        float sway = sway_low * height * std::sin(t * 7 + phase) + sway_high * height * std::sin(t * 19 + phase);
        return up * z + lean * (t * (.55f + .45f * t)) + bend * (sway * t);
    }

    float girth(float z) const {
        float t = saturate(std::max(z, 0.f) / height);
        float form = std::pow((1 - t) / (1 - 1.37f / height), taper);
        return std::max(.007f, radius * form * (1 + butt_swell * std::exp(-2.6f * std::max(z, 0.f))));
    }

    int at_height(float z) const {
        auto it = std::lower_bound(tree.nodes.begin(), tree.nodes.begin() + leader, z,
                                   [](const auto& n, float h) { return n.pos.z < h; });
        return int(it - tree.nodes.begin());
    }

    void stem_axis() {
        for (float z = -root_depth;;) {
            float t = saturate(z / height);
            leader = tree.add_node({pith(z), girth(z), int(tree.nodes.size()) - 1, bark, stem, 0, env.age * (1 - t)});
            if (z >= top) break;
            z = std::min(top, z + (z < 3 ? .14f : .22f));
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
            float reach = radius * r.range(root_reach * .75f, root_reach * 1.25f) * (.8f + .2f * buttress[i].strength);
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
    // too, so the caller can colour the vertex it places.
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
    void bole(int sides, float ring) {
        std::vector<float> levels;
        for (float z = -root_depth; z < top - .02f; z += ring * (z < 2.6f ? 1 : z < 7 ? 2.2f : z < 15 ? 4.8f : 9))
            levels.push_back(z);
        levels.push_back(top);
        Mesh m;
        m.name = "Bole";
        m.default_material = bark;
        m.default_part = stem;
        m.albedo_blend = .9f;
        size_t count = levels.size() * sides + 1;
        m.positions.reserve(count);
        m.attrs.reserve(count);
        m.vertex_albedo.reserve(count);
        float splinter = Rng(seed.child("fracture")).uniform() * kTwoPi;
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
            o.radial_segments_base = k ? 36 : limb_sides;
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
                    m.positions[i] += m.normals[i] * (std::min(.055f, .13f * radius) * g);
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

    void snow_pad(Vec3 size) {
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
        p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("snow"), size, o));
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

    // Point on the ground at a given distance from the bole.
    Vec3 around(Rng& r, float dist) const { return ground(radial(r.uniform() * kTwoPi) * dist); }

    void windfall(int count, float extent) {
        auto sticks = strands("Windfall", deadwood, litter, Type::RoundBSpline);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("windfall", i));
            Vec3 a = around(r, radius * 1.35f + extent * std::sqrt(r.uniform()));
            Vec3 d = radial(r.uniform() * kTwoPi);
            float len = .12f + .8f * std::pow(r.uniform(), 2.f);
            float bow = r.range(-.12f, .12f);
            Vec3 c = ground(a + d * len), b = ground(lerp(a, c, .5f) + cross(up, d) * (bow * len));
            float w = .0025f + .011f * len * r.uniform();
            sticks.add_strand({a + up * w, b + up * (w + .012f), c + up * w}, {w, w * .8f, w * .35f},
                              r.range(-.95f, .3f));
            if (!r.chance(.6f)) continue;
            float hand = r.chance(.5f) ? .2f : -.2f;
            Vec3 e = ground(b + d * (.24f * len) + cross(up, d) * (hand * len));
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
            Vec3 p = around(r, dist);
            float patch = .62f + 1.1f * gradient_noise(p * .8f) - smoothstep(.25f, 1.f, dist / extent + .3f * gradient_noise(p * .31f));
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
            Vec3 p = around(r, radius * 1.7f + extent * std::sqrt(r.uniform()));
            float pitch = r.range(-.12f, .1f);
            Vec3 axis = radial(r.uniform() * kTwoPi) + up * pitch;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.45f, 1.0f));
            s.snow = env.snow_load;
            float scale = r.range(.75f, 1.12f);
            float roll = r.uniform() * kTwoPi;
            out.instances[cone_id].add(upright(p + up * (.7f * half_width * scale), axis, roll, scale), s);
        }
    }

    // Tufted grass where light reaches the floor.
    void tufts(const char* name, int count, float inner, float outer, float tall, float drought) {
        Prototype p;
        p.name = name;
        p.curves.push_back(strands("Blades", mat_id(B::LiveGrass), grass));
        p.curves.push_back(strands("Cured blades", mat_id(B::DryGrass), grass));
        float cured = .25f + .5f * smoothstep(.45f, .8f, env.season) - .2f * env.moisture + drought;
        for (int i = 0; i < 130; ++i) {
            Rng r(seed.child("blade", i));
            Vec3 d = radial(i * golden);
            float arch = r.uniform();
            Vec3 foot = d * (.05f * arch) - up * .02f;
            float h = tall * r.range(.42f, 1.f);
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
            Vec3 q = around(r, dist);
            float patch = gradient_noise(q * .6f + up * 5);
            float fade = smoothstep(.6f, 1.f, dist / outer);
            if (!r.chance(.45f + 1.3f * patch - .4f * fade)) continue;
            if (r.chance(env.burn_severity)) continue;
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
        // Stem volume from a form factor, with a share for limbs and foliage.
        out.estimated_mass_kg = 1.18 * wood_density * kPi * radius * radius * height * .37;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "loblolly_pine";
    out.category = "vegetation.tree";
    Loblolly(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("loblolly_pine", "vegetation.tree", "Mature Piedmont loblolly pine (Pinus taeda)", generate)
