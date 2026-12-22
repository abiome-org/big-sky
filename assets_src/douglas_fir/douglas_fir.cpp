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

struct DouglasFir {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Furrowed bole", "tree.trunk");
    PartId roots = out.register_part("Lateral roots", "tree.root");
    PartId limbs = out.register_part("Boughs", "tree.branch");
    PartId dead = out.register_part("Self-pruned limbs", "tree.deadwood");
    PartId twig = out.register_part("Branchlets", "tree.twig");
    PartId foliage = out.register_part("Needles", "tree.foliage");
    PartId cones = out.register_part("Bracted seed cones", "tree.cone");
    PartId litter = out.register_part("Needle cast and windfall", "ground.litter");
    PartId stones = out.register_part("Cobbles", "ground.rock");
    PartId grass = out.register_part("Sword fern and sedge", "ground.understory");
    MaterialId bark, limb_bark, deadwood, shoot_wood, mature, flush, straw, scales, bract, fern_leaf;
    std::vector<Root> buttress;
    float height, top, radius, crown, spread, phase, density;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0, snow_id = 0;

    static constexpr float taper = .74f, butt_swell = .17f, flare_scale = .52f, flare_decay = 1.25f;
    static constexpr float wood_density = 450;

    DouglasFir(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(33, 39) * (.70f + .46f * env.age)), 8, 90);
        // Open-grown coastal stems carry about 3 cm of diameter per metre.
        radius = .5f * clampf(params.get_float("dbh", height * r.range(.0275f, .0325f) * (.72f + .43f * env.age)), .15f, 4);
        float ratio = params.get_float("crown_ratio", r.range(.78f, .84f) - .14f * env.age);
        crown = height * (1 - clampf(ratio, .25f, .95f));
        spread = params.get_float("crown_radius", height * r.range(.150f, .170f));
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * (height * (r.range(.006f, .018f) + .06f * env.wind_damage));
        // Severe storms take the leader out of the crown.
        top = height * (env.wind_damage > .7f ? 1 - .5f * (env.wind_damage - .35f) * (1 - crown / height) : 1);
        tree.name = "Pseudotsuga menziesii";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Douglas-fir cork";
        m.reflectance = Spectrum12::from_rgb_and_nir({.092f, .058f, .040f}, .16f);
        m.weathering_tint = {.048f, .040f, .031f};
        m.roughness = .94f;
        m.coat_roughness = .7f;
        m.bump_scale = 47;
        m.bump_strength = 1.25f;
        m.density_kg_m3 = 440;
        bark = lib.register_material(m);
        m.name = "Douglas-fir limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.074f, .056f, .043f}, .17f);
        limb_bark = lib.register_material(m);
        m.name = "Douglas-fir shoots";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = Spectrum12::from_rgb_and_nir({.105f, .066f, .034f}, .24f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Weathered limbs";
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .108f, .089f}, .25f);
        deadwood = lib.register_material(m);

        // Leaf optics for PSME from the species index. Shoots shade
        // themselves, so mature foliage loses about half in the visible.
        Spectrum12 leaf{{.04343f, .04529f, .04668f, .09791f, .12946f, .07707f, .05627f, .04005f, .306f, .5156f,
                         .52119f, .51242f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00003f, .0001f, .0011f, .036f, .054f, .0234f, .0108f, .0009f, .2636f, .38535f, .38013f,
                            .377f}};
        m.roughness = .58f;
        m.coat_weight = .06f;
        m.coat_roughness = .4f;
        m.weathering_tint = {.034f, .046f, .022f};
        auto needles = [&](const char* name, float gain, Vec3 hue) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i) {
                float tint = i < 3 ? hue.z : i < 5 ? hue.y : hue.x;
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain * tint : 1);
            }
            return lib.register_material(m);
        };
        mature = needles("Douglas-fir needles", .47f, {.92f, 1, .72f});
        float spring = 1 - smoothstep(.04f, .22f, std::abs(env.season - .36f));
        flush = needles("Douglas-fir current growth", .66f + .5f * spring, {1 + .22f * spring, 1 + .1f * spring, .66f});
        m.name = "Sword fern";
        m.reflectance = Spectrum12::from_rgb_and_nir({.034f, .072f, .018f}, .47f);
        fern_leaf = lib.register_material(m);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Shed Douglas-fir needles";
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .072f, .035f}, .38f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Douglas-fir cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir({.158f, .083f, .038f}, .29f);
        m.bump_scale = 340;
        m.bump_strength = .2f;
        scales = lib.register_material(m);
        m.name = "Trident bracts";
        m.reflectance = Spectrum12::from_rgb_and_nir({.24f, .15f, .072f}, .36f);
        bract = lib.register_material(m);
    }

    // Needles spiral round the shoot but twist at the petiole into a loose,
    // parted spray. The lower ranks are longest and nearly at right angles.
    void shoot(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, float old) const {
        Rng r(key);
        Vec3 side = normalize(cross(up, dir) + up * r.range(-.3f, .3f));
        Vec3 n = normalize(cross(dir, side));
        float dip = r.range(.04f, .22f), veer = r.range(-.14f, .14f);
        Vec3 bend = side * veer - up * dip;
        auto at = [&](float t) { return foot + (dir + bend * t) * (t * len); };
        p.curves[0].add_strand({foot, at(.35f), at(.7f), at(1)}, {.0019f, .0015f, .0012f, .0008f}, r.range(-.6f, .5f));
        p.curves[4].add_strand({at(1), at(1) + dir * .003f, at(1) + dir * .008f}, {.0012f, .0019f, .0003f});
        int count = int(len * r.range(760, 930) * density);
        float turn = r.uniform() * kTwoPi;
        float split = old > .5f ? r.range(.45f, .8f) : r.range(-.1f, .3f);
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("needle", i));
            float t = (i + b.uniform()) / count;
            if (b.chance(.5f * old * (1 - smoothstep(0, .5f, t)))) continue;
            float a = turn + i * golden + b.range(-.2f, .2f);
            float c = std::cos(a), s = std::sin(a);
            Vec3 out_dir = normalize(side * c + n * (.62f * s + .12f));
            float pitch = 1.18f - .30f * t - .55f * smoothstep(.86f, 1, t) + b.range(-.2f, .2f);
            Vec3 d = dir * std::cos(pitch) + out_dir * std::sin(pitch);
            float size = b.range(.019f, .029f) * (1 - .3f * smoothstep(.88f, 1, t)) * (1 - .16f * s);
            float w = b.range(.00066f, .00088f);
            Vec3 q = at(t) + out_dir * .0012f;
            Vec3 tip = q + (d + dir * b.range(-.04f, .16f)) * size;
            bool dry = b.chance(old * .10f * (1 - t) * (1.3f - env.moisture));
            p.curves[dry ? 3 : t > split ? 2 : 1].add_strand({q, q + d * (.55f * size), tip}, {w * .7f, w, .00012f},
                                                             b.range(-.75f, .55f));
        }
    }

    // Two-year branchlet: a drooping rachis with alternate side shoots that
    // hang below its plane.
    void sprays() {
        for (int v = 0; v < fronds; ++v) {
            Prototype p;
            p.name = "Pendulous branchlet " + std::to_string(v);
            p.curves.push_back(strands("Shoot axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Mature needles", mature, foliage));
            p.curves.push_back(strands("Current needles", flush, foliage));
            p.curves.push_back(strands("Senescent needles", straw, foliage));
            p.curves.push_back(strands("Pointed buds", scales, twig, Type::RoundBSpline));
            Seed key = seed.child("frond", v);
            Rng r(key);
            float len = r.range(.44f, .58f), sag = r.range(.12f, .34f), veer = r.range(-.14f, .14f);
            auto at = [&](float t) {
                return Vec3{t * len * (1 - .3f * sag * t), veer * len * t * t, -sag * len * t * t};
            };
            p.curves[0].add_strand({{}, at(.25f), at(.5f), at(.75f)}, {.0042f, .0036f, .0028f, .002f});
            int arms = r.range_int(9, 13);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .04f + .72f * (j + .6f * b.uniform()) / arms;
                float hand = j % 2 ? 1.f : -1.f;
                float drop = b.range(-.62f, .02f);
                Vec3 d = normalize(radial(hand * b.range(.62f, 1.08f)) + up * drop);
                float reach = len * b.range(.34f, .54f) * (1.1f - .62f * t);
                shoot(p, arm, at(t), d, reach, 1 - .5f * t);
                int forks = reach > .15f ? b.range_int(2, 4) : b.range_int(0, 1);
                for (int k = 0; k < forks; ++k) {
                    Seed bud = arm.child("fork", k);
                    Rng f(bud);
                    float u = .22f + .6f * (k + f.uniform()) / forks;
                    float yaw = (k % 2 ? 1.f : -1.f) * f.range(.55f, .95f);
                    Vec3 e = d * std::cos(yaw) + normalize(cross(up, d)) * std::sin(yaw) - up * f.range(0, .35f);
                    shoot(p, bud, at(t) + d * (u * reach), normalize(e), reach * f.range(.3f, .52f), .25f);
                }
            }
            for (int j = 0; j < 4; ++j)
                shoot(p, key.child("axis", j), at(j * .25f), normalize(at(j * .25f + .25f) - at(j * .25f)), len * .25f,
                      j < 2 ? .9f : .2f);
            prototype(std::move(p));
        }
    }

    void cone() {
        ConeShape c{.074f, .034f, .023f, .62f, .30f, 38, .55f};
        Prototype p;
        p.name = "Bracted cone";
        p.meshes.push_back(cone_scales(seed.child("cone"), c, scales, cones));
        // A three-pronged bract grows past every scale, pressed to its back.
        auto tines = strands("Bracts", bract, cones);
        for (int i = 0; i < c.scales; ++i) {
            float t = (i + .5f) / c.scales;
            Rng r(seed.child("bract", i));
            Vec3 x = radial(i * golden), y = cross(up, x);
            float girth_here = .5f * c.width * std::max(.2f, cone_bulge(c, t));
            Vec3 foot = up * (c.length * (.05f + .88f * t)) + x * (girth_here * .8f);
            Vec3 d = normalize(up + x * r.range(.25f, .75f));
            float len = r.range(.011f, .016f);
            tines.add_strand({foot, foot + d * (.5f * len), foot + d * len}, {.0019f, .0014f, .0002f}, .3f);
            for (float hand : {-1.f, 1.f})
                tines.add_strand({foot + d * (.4f * len), foot + d * (.78f * len) + y * (hand * .0034f)},
                                 {.0012f, .0002f}, .1f);
        }
        p.curves.push_back(std::move(tines));
        cone_id = prototype(std::move(p));
    }

    // Bark plates interlace around long, spindle-shaped furrows. Weather greys
    // the ridge crests; the flanks keep the red-brown and tan of fresh cork.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * std::min(radius, 1.1f) + up * z + Vec3{3.1f, 7.7f, phase};
        float old = (1 - smoothstep(.16f, .74f, z / height)) * (.5f + .7f * env.age);
        float warp = gradient_noise(q * Vec3{4.6f, 4.6f, 1.2f});
        float fine = fbm(q * Vec3{34, 34, 9}, 3);
        Vec2 cell = worley_noise(q * Vec3{8.6f, 8.6f, 1.45f} + Vec3(.62f * warp + .12f * fine));
        float ridge = smoothstep(.02f, .27f, cell.y - cell.x);
        Vec2 chip = worley_noise(q * Vec3{19, 19, 5.5f} + Vec3(.4f * fine));
        float crack = 1 - smoothstep(.01f, .13f, chip.y - chip.x);
        float shade = saturate(.12f + .95f * ridge - .30f * crack * ridge + .30f * fine);
        float depth = std::min(.075f, .125f * r) * old;
        Vec3 flank = lerp({.020f, .0105f, .007f}, {.110f, .052f, .028f}, smoothstep(.12f, .72f, shade));
        float grey = smoothstep(.48f, .95f, shade + .22f * warp) * (.35f + .6f * env.weathering);
        Vec3 rgb = lerp(flank, {.108f, .082f, .063f}, grey);
        // Resin-blistered grey skin survives in the upper crown.
        Vec3 young = Vec3{.090f, .078f, .064f} * (1 + .5f * fine);
        rgb = lerp(young, rgb, smoothstep(.12f, .5f, old));
        float damp = .30f * d.y + .9f * warp + .55f * env.moisture - .16f * z;
        float moss = .75f * smoothstep(.22f, .7f, damp + .3f * fine);
        rgb = lerp(rgb, {.040f, .058f, .016f}, moss);
        return {depth * (ridge * (.82f + .5f * warp) - .66f + .42f * fine - .3f * crack), rgb, .07f + .15f * shade + .1f * moss, shade};
    }

    void lateral(Seed key, int parent, Vec3 dir, float reach, float light, float hang) {
        Rng r(key);
        Vec3 p = tree.nodes[parent].pos;
        float width = std::min(.6f * tree.nodes[parent].radius, .0035f + .0085f * reach);
        int steps = std::clamp(int(reach * 3.3f + .5f), 1, 6);
        int node = parent;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            Vec3 wander = b.unit_sphere() * .13f;
            dir = normalize(dir + wander - up * (hang * .34f));
            Vec3 from = p;
            p += dir * (reach / steps);
            node = tree.add_node({p, std::max(.0024f, lerpf(width, .0024f, t)), node, limb_bark, limbs, 2, 1 - .8f * t});
            float bright = light * (.72f + .28f * t);
            if (j == steps) spray(joint, p - dir * .05f, dir, 1, bright);
            float hand = (j + int(key.value & 1)) % 2 ? 1.f : -1.f;
            float fork = b.range(.45f, 1.05f);
            Vec3 d = normalize(dir * fork + cross(up, dir) * hand - up * b.range(.05f, .25f + hang));
            Vec3 q = lerp(from, p, b.uniform());
            spray(joint.child("side"), q, d, b.range(.72f, 1.02f), bright);
            if (b.chance(.55f * density)) {
                Vec3 e = normalize(dir * .7f - cross(up, dir) * hand - up * b.range(.1f, .4f + hang));
                spray(joint.child("other"), p, e, b.range(.68f, .98f), bright);
            }
        }
        if (dir.z < .3f && tree.nodes[node].pos.z > crown + .35f * (height - crown) && r.chance(.085f * env.age * light)) {
            int count = r.range_int(1, 3);
            for (int j = 0; j < count; ++j) {
                Vec3 lateral_offset = r.unit_sphere() * .06f;
                Vec3 hang_dir = -up + r.unit_sphere() * .22f;
                out.instances[cone_id].add(upright(p + lateral_offset - up * .04f, hang_dir, j * 2.f, 1));
            }
        }
    }

    // Lower boughs sweep down under their own weight and turn up at the tips;
    // upper ones still climb towards the leader.
    void bough(Seed key, float z, float angle, float reach, bool internodal) {
        Rng r(key);
        float level = saturate((z - crown) / (height - crown));
        int base = std::min(leader - 1, at_height(z));
        float width = std::min(.5f * tree.nodes[base].radius, .007f + .0125f * reach);
        float exposed = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.03f + env.wind_damage * (.12f + .55f * exposed))) {
            snag(key.child("break"), z, angle, reach * r.range(.15f, .5f), width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float rise = lerpf(-.34f, .62f, std::pow(level, 1.15f)) + r.range(-.13f, .13f) - .4f * env.snow_load;
        float sag = r.range(.10f, .34f) * (1 - level);
        float curl = r.range(.42f, .85f) * (1 - .55f * level) - .35f * env.snow_load;
        float sweep = r.range(-.3f, .3f);
        float hang = (1 - .75f * level) * r.range(.5f, 1.15f);
        int steps = std::clamp(int(reach * 3.9f), 3, 24);
        Vec3 p = tree.nodes[base].pos;
        int node = base;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float slope = rise - sag * std::sin(t * kPi) + curl * smoothstep(.55f, 1, t);
            float yaw = b.range(-.11f, .11f);
            Vec3 d = normalize(axis + across * (sweep * t + yaw) + up * (slope + b.range(-.09f, .09f)));
            p += d * (reach / steps);
            float size = std::max(.0032f, width * std::pow(1 - .94f * t, .85f));
            node = tree.add_node({p, size, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.05f, .85f, t) * (.75f + .25f * level);
            if (j == steps) {
                spray(joint, p - d * .04f, d, 1, 1);
                spray(joint.child("a"), p - d * .1f, d + across * .8f - up * .2f, .85f, 1);
                spray(joint.child("b"), p - d * .1f, d - across * .8f - up * .2f, .85f, 1);
            }
            // The shaded inner third carries only dead twigs on old boughs.
            float bare = reach > 1.6f ? .20f * (1 - .5f * level) : .07f;
            if (t < bare) continue;
            if (t > .3f && b.chance(.5f)) spray(joint.child("dorsal"), p, d + up * b.range(.05f, .5f), .8f, light);
            float taper_out = std::min(1.f, 1.5f * (1 - t) + .20f) * smoothstep(bare - .12f, bare + .25f, t);
            for (int k = 0; k < 2; ++k) {
                Seed branch = joint.child("side", k);
                Rng s(branch);
                if (s.chance(internodal ? .35f : .12f)) continue;
                float hand = k ? 1.f : -1.f;
                float along = s.range(.45f, 1.05f);
                Vec3 v = normalize(across * hand + axis * along + up * (.4f * slope - s.range(.05f, .3f) * hang));
                float len = std::min(1.35f, reach * s.range(.26f, .46f)) * taper_out;
                if (len < .3f) spray(branch, p, v, .55f + 1.2f * len, light);
                else lateral(branch, node, v, len, light, hang);
            }
        }
    }

    void canopy() {
        float span = height - crown;
        float z = crown, z_end = std::min(height - .5f, top - .1f);
        for (int i = 0; z < z_end; ++i) {
            Seed key = seed.child("whorl", i);
            Rng r(key);
            float t = (z - crown) / span;
            int count = r.range_int(t < .08f ? 2 : 3, 5);
            float start = r.uniform() * kTwoPi;
            float power = r.range(.68f, 1.16f);
            // Neighbours and storms leave whole years short or one-sided.
            float gap = r.uniform() * kTwoPi;
            for (int j = 0; j < 2 * count; ++j) {
                Seed limb = key.child("limb", j);
                Rng b(limb);
                bool internodal = j >= count;
                if (internodal && !b.chance(.5f)) continue;
                float a = start + j * kTwoPi / count + (internodal ? .5f * kTwoPi / count : 0) + b.range(-.3f, .3f);
                float shape = std::pow(1 - t, .80f) * (.62f + .38f * smoothstep(0, .20f, t));
                float reach = spread * shape * power * b.range(.78f, 1.15f) * (1 - .28f * smoothstep(.6f, 1, std::cos(a - gap)));
                reach *= 1 + .12f * std::cos(a - phase);
                if (internodal) reach *= b.range(.32f, .68f);
                float h = z + (internodal ? b.range(.1f, .4f) : b.range(-.07f, .07f));
                bough(limb, std::min(h, z_end), a, std::max(.28f, reach), internodal);
            }
            z += r.range(.46f, .92f) * (1 - .42f * t);
        }
        Vec3 tip = pith(top);
        if (top > .97f * height) {
            for (int j = 0; j < 3; ++j) spray(seed.child("leader", j), tip - up * (.42f * j), up + radial(j * golden) * .05f, .85f, 1, 3);
            for (int j = 0; j < 9; ++j)
                spray(seed.child("spire", j), tip - up * (.12f + .09f * j), up * .9f + radial(j * golden) * .8f, .6f + .04f * j, 1);
        }
        int stubs = int(crown * (1.5f + env.age));
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs;
            float reach = .06f + 2.3f * std::pow(t, 2.6f) * r.uniform();
            reach *= std::min(1.f, height / 25);
            float width = r.range(.010f, .019f) + .006f * reach;
            snag(key, crown * (.22f + .88f * t), phase + j * golden, reach, width);
        }
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .5f * height;
        h.preferred_camera_dist = 1.45f * height;
        h.slope_deg = 3;
        // Litter has to sit exactly on the patch, whose relief has a seed of
        // its own, so only the shared slope plane is used.
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::PineDuffLitter);
        h.accent_radius = .6f * spread;
        h.grass_density = .8f;
        rocks(7, spread);
        windfall(170, 1.35f * spread);
        Prototype cast;
        cast.name = "Needle cast";
        auto fallen = strands("Shed needles", straw, litter);
        auto flakes = strands("Bark flakes", bark, litter);
        for (int i = 0; i < 230; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .19f;
            Vec3 p{xy.x, xy.y, r.range(0, .007f)};
            Vec3 d = radial(r.uniform() * kTwoPi);
            float tint = r.range(-.95f, .55f);
            if (i < 7) flakes.add_strand({p, p + d * r.range(.012f, .04f) + up * .003f}, {.005f, .003f}, tint);
            else fallen.add_strand({p, p + d * r.range(.016f, .028f)}, {.00085f, .0004f}, tint);
        }
        cast.curves.push_back(std::move(fallen));
        cast.curves.push_back(std::move(flakes));
        drift(prototype(std::move(cast)), 3600, 1.5f * spread);
        fallen_cones(int(80 * env.age), 1.2f * spread, .017f);
        ferns(int(16 + 14 * env.moisture), radius + 1.1f, 1.45f * spread);
        tufts(520, radius + .8f, 1.6f * spread);
    }

    void grow() {
        sprays();
        cone();
        if (env.snow_load > 0) snow_pad();
        stem_axis();
        root_fan(7);
        canopy();
        bole(288);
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
    out.asset_name = "douglas_fir";
    out.category = "vegetation.tree";
    DouglasFir(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("douglas_fir", "vegetation.tree", "Mature Douglas-fir (Pseudotsuga menziesii)", generate)
