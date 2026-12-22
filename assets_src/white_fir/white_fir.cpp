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

struct WhiteFir {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Fissured bole", "tree.trunk");
    PartId roots = out.register_part("Lateral roots", "tree.root");
    PartId limbs = out.register_part("Whorled boughs", "tree.branch");
    PartId dead = out.register_part("Shaded-out branches", "tree.deadwood");
    PartId twig = out.register_part("Shoots", "tree.twig");
    PartId foliage = out.register_part("Upswept needles", "tree.foliage");
    PartId cones = out.register_part("Erect seed cones", "tree.cone");
    PartId litter = out.register_part("Needle cast and windfall", "ground.litter");
    PartId stones = out.register_part("Granite", "ground.rock");
    PartId grass = out.register_part("Sedge", "ground.understory");
    MaterialId bark, limb_bark, deadwood, shoot_wood, mature, flush, straw, scales;
    std::vector<Root> buttress;
    float height, top, radius, crown, spread, phase, density, glaucous;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0, snow_id = 0;

    static constexpr float taper = .80f, butt_swell = .15f, flare_scale = .36f, flare_decay = 1.1f;
    static constexpr float wood_density = 370;

    WhiteFir(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(25.5f, 30.5f) * (.72f + .43f * env.age)), 4, 65);
        radius = .5f * clampf(params.get_float("dbh", height * r.range(.0255f, .0295f) * (.7f + .45f * env.age)), .08f, 2.4f);
        float ratio = params.get_float("crown_ratio", r.range(.91f, .95f) - .11f * env.age);
        crown = height * (1 - clampf(ratio, .3f, .97f));
        spread = params.get_float("crown_radius", height * r.range(.150f, .168f));
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        glaucous = saturate(params.get_float("glaucous", r.range(.55f, .85f)));
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * (height * (r.range(.004f, .012f) + .06f * env.wind_damage));
        top = height * (env.wind_damage > .7f ? 1 - .5f * (env.wind_damage - .35f) * (1 - crown / height) : 1);
        tree.name = "Abies concolor";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "White fir cork";
        m.reflectance = Spectrum12::from_rgb_and_nir({.150f, .134f, .114f}, .235f);
        m.weathering_tint = {.092f, .086f, .074f};
        m.roughness = .92f;
        m.coat_roughness = .65f;
        m.bump_scale = 58;
        m.bump_strength = 1.05f;
        m.density_kg_m3 = 420;
        bark = lib.register_material(m);
        m.name = "White fir limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .117f, .100f}, .22f);
        m.bump_strength = .5f;
        limb_bark = lib.register_material(m);
        m.name = "White fir shoots";
        m.reflectance = Spectrum12::from_rgb_and_nir({.140f, .112f, .068f}, .26f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Dead branchwood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.132f, .117f, .099f}, .26f);
        deadwood = lib.register_material(m);

        // ABCO leaf optics from the species index, plus the scattering of the
        // epicuticular wax that silvers both faces of the needle.
        Spectrum12 leaf{{.04344f, .04533f, .04718f, .10437f, .13712f, .08203f, .05921f, .04043f, .3136f, .51665f,
                         .5222f, .51297f}};
        Spectrum12 wax{{.080f, .084f, .083f, .062f, .044f, .043f, .041f, .038f, .02f, .01f, .008f, .006f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00003f, .0001f, .0012f, .0369f, .0549f, .0242f, .0115f, .001f, .25933f, .36967f, .36459f,
                            .3608f}};
        m.roughness = .6f;
        m.coat_weight = .07f;
        m.coat_roughness = .42f;
        m.weathering_tint = {.045f, .058f, .040f};
        auto needles = [&](const char* name, float gain, float bloom) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i)
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain : 1) + bloom * glaucous * wax.v[i];
            return lib.register_material(m);
        };
        mature = needles("White fir needles", .47f, .32f);
        float spring = 1 - smoothstep(.04f, .22f, std::abs(env.season - .38f));
        flush = needles("White fir current growth", .66f + .35f * spring, .75f);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Shed fir needles";
        m.reflectance = Spectrum12::from_rgb_and_nir({.142f, .086f, .043f}, .40f);
        straw = lib.register_material(m);
        // Cones ripen on the tree from olive through purplish brown.
        float ripe = smoothstep(.5f, .8f, env.season);
        m = lib.get(mat_id(B::PineCone));
        m.name = "White fir cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp({.150f, .165f, .074f}, {.172f, .124f, .088f}, ripe), .34f);
        m.bump_scale = 330;
        m.bump_strength = .12f;
        scales = lib.register_material(m);
    }

    // Long flat needles leave a round shoot on every side, then twist at the
    // base and sweep up, so a branch seen end-on makes a shallow U.
    void shoot(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, float old) const {
        Rng r(key);
        Vec3 side = normalize(cross(up, dir) + up * r.range(-.10f, .10f));
        Vec3 n = normalize(cross(dir, side));
        float rise = r.range(-.03f, .10f);
        auto at = [&](float t) { return foot + (dir + up * (rise * t)) * (t * len); };
        p.curves[0].add_strand({foot, at(.35f), at(.7f), at(1)}, {.0030f, .0025f, .0021f, .0015f}, r.range(-.5f, .5f));
        p.curves[4].add_strand({at(1), at(1) + dir * .004f, at(1) + dir * .009f}, {.0017f, .0029f, .0008f}, .2f);
        int count = int(len * r.range(560, 680) * density);
        float turn = r.uniform() * kTwoPi;
        float split = r.range(.3f, .6f) * old;
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("needle", i));
            float t = (i + b.uniform()) / count;
            if (b.chance(.35f * old * (1 - smoothstep(0, .4f, t)))) continue;
            float a = turn + i * golden + b.range(-.15f, .15f);
            float c = std::cos(a), s = std::sin(a);
            Vec3 start = normalize(side * c + n * (.4f * s));
            Vec3 aim = normalize(side * (c * (.95f - .30f * std::max(0.f, s))) + n * (.42f + .55f * std::abs(s)));
            float pitch = 1.24f - .22f * t - .50f * smoothstep(.88f, 1, t) + b.range(-.12f, .12f);
            float size = b.range(.036f, .056f) * (1 - .28f * smoothstep(.85f, 1, t)) * (1 - .22f * std::max(0.f, s));
            float w = b.range(.00095f, .00122f);
            Vec3 q = at(t) + start * .002f;
            Vec3 d0 = dir * std::cos(pitch) + start * std::sin(pitch), d1 = dir * std::cos(pitch) + aim * std::sin(pitch);
            Vec3 mid = q + lerp(d0, d1, .5f) * (.48f * size);
            Vec3 tip = mid + normalize(d1 + n * .22f) * (.54f * size);
            bool dry = b.chance(old * .07f * (1 - t) * (1.35f - env.moisture));
            p.curves[dry ? 3 : t > split ? 2 : 1].add_strand({q, mid, tip}, {w * .6f, w, w * .38f}, b.range(-.7f, .5f));
        }
    }

    // Fir branchlets are stiff and strictly two-ranked: opposite side shoots
    // in one plane, each year's pair shorter than the last.
    void sprays() {
        for (int v = 0; v < fronds; ++v) {
            Prototype p;
            p.name = "Tiered branchlet " + std::to_string(v);
            p.curves.push_back(strands("Shoot axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Mature needles", mature, foliage));
            p.curves.push_back(strands("Current needles", flush, foliage));
            p.curves.push_back(strands("Senescent needles", straw, foliage));
            p.curves.push_back(strands("Resin-coated buds", scales, twig, Type::RoundBSpline));
            Seed key = seed.child("frond", v);
            Rng r(key);
            float len = r.range(.44f, .56f), sag = r.range(-.05f, .09f), veer = r.range(-.08f, .08f);
            auto at = [&](float t) { return Vec3{t * len, veer * len * t * t, -sag * len * t * t}; };
            p.curves[0].add_strand({{}, at(.25f), at(.5f), at(.75f)}, {.0052f, .0046f, .0038f, .003f});
            int years = r.range_int(3, 4);
            for (int j = 0; j < years; ++j) {
                float t = (j + .35f) / (years + .4f);
                for (int k = 0; k < 2; ++k) {
                    Seed arm = key.child("arm", 2 * j + k);
                    Rng b(arm);
                    if (b.chance(.08f)) continue;
                    float hand = k ? 1.f : -1.f;
                    Vec3 d = normalize(radial(hand * b.range(.72f, 1.0f)) + up * (.02f + .06f * j));
                    float reach = len * b.range(.40f, .52f) * (1.12f - .72f * t);
                    shoot(p, arm, at(t), d, reach, .9f - .7f * t);
                    if (reach < .13f) continue;
                    for (int q = 0; q < 2; ++q) {
                        Seed fork = arm.child("fork", q);
                        Rng f(fork);
                        float yaw = (q ? 1.f : -1.f) * f.range(.62f, .85f);
                        Vec3 e = d * std::cos(yaw) + normalize(cross(up, d)) * std::sin(yaw);
                        shoot(p, fork, at(t) + d * (.46f * reach), normalize(e), reach * f.range(.36f, .5f), .1f);
                    }
                }
            }
            for (int j = 0; j < 3; ++j)
                shoot(p, key.child("axis", j), at(j / 3.f), normalize(at((j + 1) / 3.f) - at(j / 3.f)), len / 3, .9f - .4f * j);
            prototype(std::move(p));
        }
    }

    // Barrel cones stand on the top whorls and shatter there; only their
    // spindles are left by winter.
    void cone() {
        ConeShape c{.096f, .040f, .025f, .34f, .16f, 128, .20f};
        Prototype p;
        p.name = "Erect barrel cone";
        p.meshes.push_back(cone_scales(seed.child("cone"), c, scales, cones));
        auto resin = strands("Resin beads", mat_id(B::PonderosaSapwood), cones, Type::RoundBSpline);
        for (int i = 0; i < 14; ++i) {
            Rng r(seed.child("resin", i));
            float a = r.uniform() * kTwoPi, z = r.range(.02f, .085f);
            Vec3 q = radial(a) * .0205f + up * z;
            resin.add_strand({q, q - up * .002f, q - up * r.range(.003f, .009f)}, {.0009f, .0012f, .0006f}, .6f);
        }
        p.curves.push_back(std::move(resin));
        cone_id = prototype(std::move(p));
    }

    // Ash-grey cork, split by rounded, wandering fissures whose walls show
    // the tan and red-brown inner bark.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * radius + up * z + Vec3{9.1f, 4.4f, phase};
        float old = (1 - smoothstep(.12f, .62f, z / height)) * (.45f + .75f * env.age);
        float warp = gradient_noise(q * Vec3{6, 6, 1.7f});
        float fine = fbm(q * Vec3{42, 42, 15}, 3);
        Vec2 cell = worley_noise(q * Vec3{11.5f, 11.5f, 2.1f} + Vec3(.75f * warp + .14f * fine));
        float ridge = smoothstep(.01f, .30f, cell.y - cell.x);
        Vec2 check = worley_noise(q * Vec3{21, 21, 9} + Vec3(.4f * fine));
        float crack = 1 - smoothstep(.01f, .11f, check.y - check.x);
        float shade = saturate(.10f + .92f * ridge - .26f * crack * ridge + .30f * fine);
        Vec3 wall = lerp({.040f, .026f, .018f}, {.145f, .096f, .060f}, smoothstep(.1f, .55f, shade));
        Vec3 crest = lerp({.150f, .134f, .114f}, {.205f, .192f, .170f}, saturate(.5f + 1.3f * warp + .5f * fine));
        Vec3 rgb = lerp(wall, crest, smoothstep(.38f, .72f, shade));
        // Young bark is smooth, pale and dotted with resin blisters.
        Vec2 blister = worley_noise(q * Vec3{26, 26, 38});
        float bump = 1 - smoothstep(.08f, .26f, blister.x);
        Vec3 young = Vec3{.162f, .152f, .134f} * (1 + .35f * fine + .18f * bump);
        float mature_bark = smoothstep(.1f, .45f, old);
        rgb = lerp(young, rgb, mature_bark);
        float lichen = smoothstep(.25f, .55f, gradient_noise(q * Vec3{7, 7, 4}) + .2f * d.y + .2f * fine);
        rgb = lerp(rgb, {.098f, .118f, .052f}, .45f * lichen * (.3f + env.moisture));
        float depth = std::min(.042f, .115f * r) * old;
        return {depth * (ridge * (.85f + .4f * warp) - .64f + .34f * fine - .22f * crack) + .0016f * bump * (1 - mature_bark),
                rgb, .10f + .16f * shade, shade};
    }

    // Tiers stay level: laterals are held stiffly in the plane of the bough.
    void bough(Seed key, float z, float angle, float reach, float level) {
        Rng r(key);
        int base = std::min(leader - 1, at_height(z));
        float width = std::min(.46f * tree.nodes[base].radius, .006f + .0118f * reach);
        float exposed = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.018f + env.wind_damage * (.12f + .5f * exposed))) {
            snag(key.child("break"), z, angle, reach * r.range(.15f, .5f), width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float rise = lerpf(-.30f, .62f, std::pow(level, 1.3f)) + r.range(-.15f, .15f) - .34f * env.snow_load;
        float curl = r.range(.28f, .62f) * (1 - .6f * level);
        float sweep = r.range(-.14f, .14f);
        int steps = std::clamp(int(reach * 3.6f + .5f), 2, 20);
        Vec3 p = tree.nodes[base].pos;
        int node = base;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float yaw = sweep * t + b.range(-.05f, .05f);
            Vec3 d = normalize(axis + across * yaw + up * (rise + curl * t * t + b.range(-.10f, .10f)));
            p += d * (reach / steps);
            float size = std::max(.0036f, width * std::pow(1 - .93f * t, .85f));
            node = tree.add_node({p, size, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.05f, .85f, t) * (.74f + .26f * level);
            if (j == steps) {
                spray(joint, p - d * .06f, d + up * .12f, 1.05f, 1, .3f);
                continue;
            }
            float bare = reach > 1.5f ? .16f : .04f;
            if (t < bare) continue;
            // Fans overlap like shingles; the longest sit a third of the way out.
            float envelope = std::min(1.f, 1.35f * (1 - t) + .18f) * smoothstep(bare - .15f, bare + .2f, t);
            for (int k = 0; k < 2; ++k) {
                Seed branch = joint.child("side", k);
                Rng s(branch);
                if (s.chance(.07f)) continue;
                float hand = k ? 1.f : -1.f;
                float along = s.range(.62f, .92f);
                Vec3 v = normalize(across * hand + axis * along + up * (.7f * (rise + curl * t * t) + s.range(-.20f, .24f)));
                float len = std::min(1.5f, reach * s.range(.40f, .52f)) * envelope;
                if (len < .42f) spray(branch, p, v, std::max(.42f, 1.9f * len), light, .4f);
                else fan(branch, node, v, len, light);
            }
            // Epicormic shoots stand off the upper side and close the canopy.
            if (t > .2f && b.chance(.62f)) {
                float off = b.range(-.7f, .7f);
                spray(joint.child("dorsal"), p, d * .8f + across * off + up * b.range(.25f, .8f), .72f, light, .6f);
            }
        }
    }

    void fan(Seed key, int parent, Vec3 dir, float reach, float light) {
        Rng r(key);
        Vec3 p = tree.nodes[parent].pos, side = normalize(cross(up, dir));
        float width = std::min(.55f * tree.nodes[parent].radius, .004f + .007f * reach);
        int steps = std::clamp(int(reach * 3.1f + .5f), 1, 5);
        int node = parent;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float veer = b.range(-.10f, .10f);
            dir = normalize(dir + side * veer + up * b.range(-.05f, .11f));
            Vec3 from = p;
            p += dir * (reach / steps);
            node = tree.add_node({p, std::max(.0028f, lerpf(width, .0028f, t)), node, limb_bark, limbs, 2, 1 - .8f * t});
            float bright = light * (.76f + .24f * t);
            if (j == steps) spray(joint, p - dir * .1f, dir + up * .1f, 1, bright, .35f);
            for (int k = 0; k < 2; ++k) {
                if (b.chance(.12f)) continue;
                float along = b.range(.55f, 1.05f);
                Vec3 v = dir * along + side * (k ? 1.f : -1.f) + up * b.range(-.22f, .34f);
                spray(joint.child("side", k), lerp(from, p, .5f), v, (.62f + .3f * (1 - t)) * (.85f + .3f * r.uniform()), bright, .42f);
            }
        }
    }

    void canopy() {
        float span = height - crown;
        float z = crown, z_end = std::min(height - .45f, top - .08f);
        for (int i = 0; z < z_end; ++i) {
            Seed key = seed.child("whorl", i);
            Rng r(key);
            float t = (z - crown) / span;
            int count = r.range_int(4, 6);
            float start = r.uniform() * kTwoPi;
            float power = r.range(.76f, 1.14f);
            float step = r.range(.44f, .66f) * (1 - .30f * t);
            for (int j = 0; j < count; ++j) {
                Seed limb = key.child("limb", j);
                Rng b(limb);
                float a = start + j * kTwoPi / count + b.range(-.16f, .16f);
                float shape = std::pow(1 - t, .92f) * (.86f + .14f * smoothstep(0, .10f, t));
                float reach = spread * shape * power * b.range(.72f, 1.16f) * (1 + .09f * std::cos(a - phase));
                bough(limb, std::min(z_end, z + b.range(-.10f, .10f)), a, std::max(.24f, reach), t);
            }
            // Weak interwhorl shoots fill the shaded gap behind each tier.
            int fill = r.range_int(2, 4);
            for (int j = 0; j < fill; ++j) {
                Seed limb = key.child("fill", j);
                Rng b(limb);
                float a = start + (j + b.uniform()) * kTwoPi / fill;
                float reach = spread * std::pow(1 - t, .86f) * b.range(.3f, .72f);
                bough(limb, std::min(z_end, z + step * b.range(.35f, .65f)), a, std::max(.22f, reach), t);
            }
            z += step;
        }
        if (top > .97f * height) apex();
        int stubs = int(crown * (2.6f + 1.4f * env.age));
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs;
            float reach = .08f + 1.7f * std::pow(t, 1.4f) * r.uniform();
            reach *= std::min(1.f, height / 25);
            float width = r.range(.008f, .015f) + .006f * reach;
            snag(key, crown * (.2f + .95f * t), phase + j * golden, reach, width);
        }
    }

    void apex() {
        Vec3 tip = pith(top);
        for (int j = 0; j < 3; ++j)
            spray(seed.child("leader", j), tip - up * (.12f + .2f * j), up + radial(j * golden) * .06f, .46f + .1f * j, 1, 3);
        for (int j = 0; j < 9; ++j)
            spray(seed.child("spire", j), tip - up * (.16f + .055f * j), up * .55f + radial(j * golden), .42f + .035f * j, 1, .1f);
        // Erect cones line the upper side of the topmost boughs.
        float ripening = smoothstep(.30f, .46f, env.season) * (1 - smoothstep(.84f, .95f, env.season));
        int crop = int(90 * env.age * ripening);
        for (int j = 0; j < crop; ++j) {
            Rng r(seed.child("cone", j));
            float down = .6f + .115f * height * std::pow(r.uniform(), .8f);
            float reach = spread * std::pow(down / (height - crown), .86f);
            float a = r.uniform() * kTwoPi, dist = reach * r.range(.35f, .95f);
            Vec3 q = pith(height - down) + radial(a) * dist + up * (.42f * dist + .03f);
            // Seat each cone on real wood rather than on the ideal envelope.
            float best = .22f;
            int seat = -1;
            for (int k = leader + 1; k < int(tree.nodes.size()); ++k) {
                float gap = length(tree.nodes[k].pos - q);
                if (tree.nodes[k].part == limbs && gap < best) best = gap, seat = k;
            }
            if (seat < 0) continue;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.8f, 1.15f));
            Vec3 tilt = r.unit_sphere() * .1f;
            Vec3 foot = tree.nodes[seat].pos + up * tree.nodes[seat].radius;
            out.instances[cone_id].add(upright(foot, up + tilt, a, r.range(.85f, 1.15f)), s);
        }
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .5f * height;
        h.preferred_camera_dist = 1.45f * height;
        h.slope_deg = 3.5f;
        // Litter has to sit exactly on the patch, whose relief has a seed of
        // its own, so only the shared slope plane is used.
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::PineDuffLitter);
        h.accent_radius = .75f * spread;
        h.grass_density = .7f;
        rocks(11, 1.2f * spread);
        windfall(170, 1.35f * spread);
        Prototype cast;
        cast.name = "Needle cast";
        auto fallen = strands("Shed needles", straw, litter);
        auto flakes = strands("Shattered cone scales", scales, litter);
        for (int i = 0; i < 200; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .19f;
            Vec3 p{xy.x, xy.y, r.range(0, .007f)};
            Vec3 d = radial(r.uniform() * kTwoPi);
            float tint = r.range(-.95f, .55f);
            if (i < 9) flakes.add_strand({p, p + d * r.range(.010f, .02f) + up * .002f}, {.003f, .0085f}, tint);
            else fallen.add_strand({p, p + d * r.range(.03f, .05f)}, {.00115f, .0006f}, tint);
        }
        cast.curves.push_back(std::move(fallen));
        cast.curves.push_back(std::move(flakes));
        drift(prototype(std::move(cast)), 3300, 1.55f * spread);
        tufts(520, .5f * spread, 2.2f * spread);
    }

    void grow() {
        sprays();
        cone();
        if (env.snow_load > 0) snow_pad();
        stem_axis();
        root_fan(6);
        canopy();
        bole(256);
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
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "white_fir";
    out.category = "vegetation.tree";
    WhiteFir(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("white_fir", "vegetation.tree", "Sierra white fir (Abies concolor)", generate)
