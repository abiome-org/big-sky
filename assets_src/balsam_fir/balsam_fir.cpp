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

struct BalsamFir {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Blistered bole", "tree.trunk");
    PartId roots = out.register_part("Lateral roots", "tree.root");
    PartId limbs = out.register_part("Whorled boughs", "tree.branch");
    PartId dead = out.register_part("Shaded-out branches", "tree.deadwood");
    PartId twig = out.register_part("Shoots", "tree.twig");
    PartId foliage = out.register_part("Flat needles", "tree.foliage");
    PartId cones = out.register_part("Erect seed cones", "tree.cone");
    PartId litter = out.register_part("Needle cast and windfall", "ground.litter");
    PartId stones = out.register_part("Mossy till", "ground.rock");
    PartId grass = out.register_part("Wood fern", "ground.understory");
    PartId sapling = out.register_part("Fir regeneration", "vegetation.seedling");
    MaterialId bark, limb_bark, deadwood, shoot_wood, mature, flush, straw, scales, resin;
    std::vector<Root> buttress;
    float height, top, radius, crown, spread, phase, density, fruit;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0, snow_id = 0;

    static constexpr float taper = .84f, butt_swell = .12f, flare_scale = .30f, flare_decay = 1.2f;
    static constexpr float sway_low = .0018f, sway_high = .0006f, root_depth = .5f, root_reach = 4.2f;
    static constexpr float wood_density = 330, fan_joints = 4.4f;
    static constexpr int limb_sides = 12;

    BalsamFir(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(16.2f, 19.8f) * (.70f + .46f * env.age)), 2.5f, 28);
        float girth_ratio = r.range(.0158f, .0182f) * (.7f + .45f * env.age);
        radius = .5f * clampf(params.get_float("dbh", height * girth_ratio), .04f, .8f);
        float ratio = params.get_float("crown_ratio", r.range(.965f, .985f) - .07f * env.age);
        crown = height * (1 - clampf(ratio, .3f, .985f));
        spread = params.get_float("crown_radius", height * r.range(.138f, .152f));
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        fruit = clampf(params.get_float("cone_crop", 1), 0, 3);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * (height * (r.range(.003f, .011f) + .07f * env.wind_damage));
        top = height * (env.wind_damage > .7f ? 1 - .5f * (env.wind_damage - .35f) * (1 - crown / height) : 1);
        tree.name = "Abies balsamea";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Balsam fir bark";
        m.micro_detail = MicroDetailType::LimeMortar;
        m.reflectance = Spectrum12{{.09142f, .10474f, .11736f, .12977f, .14271f, .15536f, .16673f, .17855f, .19251f,
                                    .21432f, .24131f, .28265f}};
        m.weathering_tint = {.088f, .092f, .076f};
        m.roughness = .82f;
        m.coat_roughness = .6f;
        m.bump_scale = 90;
        m.bump_strength = .16f;
        m.density_kg_m3 = 430;
        bark = lib.register_material(m);
        m.name = "Balsam fir limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.112f, .103f, .086f}, .22f);
        limb_bark = lib.register_material(m);
        m.name = "Balsam fir shoots";
        m.reflectance = Spectrum12::from_rgb_and_nir({.132f, .112f, .072f}, .27f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Dead branchwood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .118f, .104f}, .25f);
        deadwood = lib.register_material(m);

        // ABBA leaf optics from the species index. The upper face is lustrous
        // and nearly wax-free, so the crown looks darker than other firs until
        // it catches the sun.
        Spectrum12 leaf{{.04343f, .04528f, .04654f, .09555f, .12649f, .07535f, .05531f, .03995f, .30101f, .50953f,
                         .51511f, .50607f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00005f, .00011f, .00194f, .0430f, .0641f, .0279f, .0130f, .0011f, .27002f, .39175f, .38649f,
                            .38292f}};
        m.roughness = .41f;
        m.coat_weight = .27f;
        m.coat_roughness = .24f;
        m.weathering_tint = {.034f, .046f, .026f};
        auto needles = [&](const char* name, float gain, float blue) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i)
                m.reflectance.v[i] = leaf.v[i] * (i < 3 ? gain * blue : i < 8 ? gain : 1);
            return lib.register_material(m);
        };
        mature = needles("Balsam fir needles", .52f, .92f);
        float spring = 1 - smoothstep(.04f, .22f, std::abs(env.season - .40f));
        flush = needles("Balsam fir current growth", .70f + .55f * spring, .80f);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Shed fir needles";
        m.reflectance = Spectrum12::from_rgb_and_nir({.108f, .082f, .050f}, .37f);
        straw = lib.register_material(m);
        // Violet all summer, browning as they dry on the branch.
        float ripe = smoothstep(.62f, .82f, env.season);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Balsam fir cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp({.078f, .050f, .076f}, {.142f, .092f, .060f}, ripe), .30f);
        m.bump_scale = 330;
        m.bump_strength = .10f;
        scales = lib.register_material(m);
        m = lib.get(mat_id(B::DefaultNeutral));
        m.name = "Canada balsam";
        m.reflectance = Spectrum12::from_rgb_and_nir({.46f, .41f, .27f}, .58f);
        m.roughness = .22f;
        m.coat_weight = .6f;
        resin = lib.register_material(m);
    }

    // Needles arise all round the shoot but twist at the petiole into two
    // flat ranks, a longer one level with the twig and a shorter one above.
    void shoot(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, float old) const {
        Rng r(key);
        Vec3 side = normalize(cross(up, dir) + up * r.range(-.12f, .12f));
        Vec3 n = normalize(cross(dir, side));
        float rise = r.range(-.05f, .08f);
        auto at = [&](float t) { return foot + (dir + up * (rise * t)) * (t * len); };
        p.curves[0].add_strand({foot, at(.35f), at(.7f), at(1)}, {.0024f, .0021f, .0018f, .0013f}, r.range(-.5f, .5f));
        p.curves[4].add_strand({at(1), at(1) + dir * .003f, at(1) + dir * .007f}, {.0014f, .0024f, .0007f}, .2f);
        int count = int(len * r.range(1050, 1250) * density);
        float split = r.range(.3f, .6f) * old;
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("needle", i));
            float t = (i + b.uniform()) / count;
            if (b.chance(.32f * old * (1 - smoothstep(0, .4f, t)))) continue;
            float hand = i % 2 ? 1.f : -1.f;
            bool crest = i % 5 < 2;
            float lift = crest ? b.range(.45f, 1.05f) : b.range(-.08f, .30f);
            Vec3 aim = side * (hand * std::cos(lift)) + n * std::sin(lift);
            float pitch = (crest ? .95f : 1.22f) - .55f * smoothstep(.86f, 1, t) + b.range(-.14f, .14f);
            float size = (crest ? b.range(.012f, .018f) : b.range(.018f, .027f)) * (1 - .25f * smoothstep(.88f, 1, t));
            float w = b.range(.00078f, .00095f);
            Vec3 d = dir * std::cos(pitch) + aim * std::sin(pitch);
            Vec3 q = at(t) + aim * .0012f;
            bool dry = b.chance(old * .06f * (1 - t) * (1.35f - env.moisture));
            p.curves[dry ? 3 : t > split ? 2 : 1].add_strand({q, q + d * (.8f * size), q + (d + n * .05f) * size},
                                                            {w * .9f, w, w * .35f}, b.range(-.7f, .5f));
        }
    }

    // A flat, cruciform branchlet: opposite side shoots in one plane, each
    // year's pair shorter than the last.
    void sprays() {
        for (int v = 0; v < fronds; ++v) {
            Prototype p;
            p.name = "Flat branchlet " + std::to_string(v);
            p.curves.push_back(strands("Shoot axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Mature needles", mature, foliage));
            p.curves.push_back(strands("Current needles", flush, foliage));
            p.curves.push_back(strands("Senescent needles", straw, foliage));
            p.curves.push_back(strands("Resinous buds", scales, twig, Type::RoundBSpline));
            Seed key = seed.child("frond", v);
            Rng r(key);
            float len = r.range(.30f, .40f), sag = r.range(-.10f, .08f), veer = r.range(-.10f, .10f);
            auto at = [&](float t) { return Vec3{t * len, veer * len * t * t, -sag * len * t * t}; };
            p.curves[0].add_strand({{}, at(.25f), at(.5f), at(.75f)}, {.0040f, .0035f, .0030f, .0024f});
            int years = r.range_int(3, 5);
            for (int j = 0; j < years; ++j) {
                float t = (j + .35f) / (years + .4f);
                for (int k = 0; k < 2; ++k) {
                    Seed arm = key.child("arm", 2 * j + k);
                    Rng b(arm);
                    if (b.chance(.10f)) continue;
                    float hand = k ? 1.f : -1.f;
                    float yaw = hand * b.range(.70f, 1.05f), pitch = b.range(-.04f, .12f);
                    Vec3 d = normalize(radial(yaw) + up * pitch);
                    float reach = len * b.range(.38f, .54f) * (1.12f - .74f * t);
                    shoot(p, arm, at(t), d, reach, .9f - .7f * t);
                    if (reach < .10f) continue;
                    for (int q = 0; q < 2; ++q) {
                        Seed fork = arm.child("fork", q);
                        Rng f(fork);
                        float turn = (q ? 1.f : -1.f) * f.range(.62f, .88f);
                        Vec3 e = d * std::cos(turn) + normalize(cross(up, d)) * std::sin(turn);
                        shoot(p, fork, at(t) + d * (.46f * reach), normalize(e), reach * f.range(.36f, .52f), .1f);
                    }
                }
            }
            for (int j = 0; j < 3; ++j)
                shoot(p, key.child("axis", j), at(j / 3.f), normalize(at((j + 1) / 3.f) - at(j / 3.f)), len / 3, .9f - .4f * j);
            prototype(std::move(p));
        }
    }

    // Tight violet barrels with bract tips just showing and beads of pitch.
    void cone() {
        ConeShape c{.070f, .025f, .0165f, .30f, .16f, 116, .24f, 0};
        Prototype p;
        p.name = "Erect violet cone";
        std::vector<ScaleTip> tips;
        p.meshes.push_back(cone_scales(seed.child("cone"), c, scales, cones, &tips));
        auto pitch = strands("Pitch beads", resin, cones, Type::RoundBSpline);
        for (size_t i = 0; i < tips.size(); i += 3) {
            Rng r(seed.child("pitch", i));
            Vec3 q = tips[i].pos + tips[i].out * .0012f;
            pitch.add_strand({q, q - up * .0015f, q - up * r.range(.003f, .008f)}, {.0006f, .0009f, .0004f}, .4f);
        }
        p.curves.push_back(std::move(pitch));
        cone_id = prototype(std::move(p));
    }

    // Thin silver-grey bark, tight as a drum, raised everywhere into resin
    // blisters that lie across the stem. Only the oldest foot turns scaly.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * radius + up * z + Vec3{7.7f, 1.9f, phase};
        float warp = gradient_noise(q * Vec3{5, 5, 2.2f});
        float fine = fbm(q * Vec3{46, 46, 60}, 3);
        // Blisters are flattened lenses, two or three to a hand's breadth.
        Vec2 cell = worley_noise(q * Vec3{27, 27, 52} + Vec3(.35f * warp));
        float blister = 1 - smoothstep(.05f, .40f, cell.x);
        blister *= smoothstep(-.35f, .15f, gradient_noise(q * Vec3{8, 8, 6}));
        float lenticel = smoothstep(.42f, .62f, gradient_noise(q * Vec3{30, 30, 150}));
        Vec3 rgb = lerp({.128f, .121f, .108f}, {.186f, .180f, .164f}, saturate(.5f + 1.2f * warp + .6f * fine));
        rgb *= 1 + .16f * blister - .30f * lenticel;
        // Branch scars leave dark crescents under each old whorl.
        float whorl = z * 2.3f + .4f * warp;
        float scar = smoothstep(.80f, 1.f, std::cos(kTwoPi * (whorl - std::floor(whorl))));
        scar *= smoothstep(.40f, .75f, std::cos(4 * a + 2.4f * std::floor(whorl)));
        rgb *= 1 - .45f * scar;
        // Crustose lichens: chalky discs, and olive films on the damp side.
        Vec2 disc = worley_noise(q * Vec3{6.5f, 6.5f, 5.2f} + Vec3(.22f * fine));
        float chalk = (1 - smoothstep(.25f, .33f + .10f * fine, disc.x)) * (1 - smoothstep(.2f, .7f, z / height));
        rgb = lerp(rgb, {.285f, .292f, .262f}, .62f * chalk);
        float film = smoothstep(.10f, .50f, gradient_noise(q * Vec3{4, 4, 1.2f}) + .28f * d.y);
        film *= 1 - smoothstep(.05f, .35f, z / height);
        rgb = lerp(rgb, {.092f, .110f, .060f}, .55f * film * (.35f + env.moisture));
        // Moss creeps up from the root collar.
        float collar = 1 - smoothstep(.05f, .42f + .35f * warp, z);
        rgb = lerp(rgb, {.046f, .066f, .022f}, .8f * collar * saturate(.35f + env.moisture + fine));
        float old = (1 - smoothstep(.02f, .16f, z / height)) * smoothstep(.45f, 1.f, env.age);
        Vec2 check = worley_noise(q * Vec3{19, 19, 11} + Vec3(.4f * fine));
        float crack = old * (1 - smoothstep(.01f, .11f, check.y - check.x));
        rgb = lerp(rgb, {.058f, .042f, .031f}, .8f * crack);
        float shade = saturate(.80f + .14f * blister - .55f * crack - .25f * scar + .12f * fine);
        return {.0024f * blister + .0008f * fine - .0045f * crack - .002f * scar + .004f * warp * radius, rgb,
                .13f + .12f * shade, shade};
    }

    // Level tiers near the top, sweeping down lower in the crown until the
    // lowest boughs brush the moss and turn up at the ends.
    void bough(Seed key, float z, float angle, float reach, float level) {
        Rng r(key);
        int base = std::min(leader - 1, at_height(z));
        float width = std::min(.46f * tree.nodes[base].radius, .0045f + .0105f * reach);
        float exposed = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.015f + env.wind_damage * (.12f + .5f * exposed))) {
            snag(key.child("break"), z, angle, reach * r.range(.15f, .5f), width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float rise = lerpf(-.34f, .80f, std::pow(level, 1.35f)) + r.range(-.12f, .12f) - .34f * env.snow_load;
        rise = std::max(rise, -.8f * z / reach);
        float curl = r.range(.30f, .60f) * (1 - .7f * level);
        float bow = r.range(-.14f, .14f);
        // Branchlets shrink with the bough, which draws the spire to a point.
        float fine = std::min(1.f, .38f + 1.05f * reach);
        int steps = std::clamp(int(reach * 4.8f + .5f), 2, 16);
        Vec3 p = tree.nodes[base].pos;
        int node = base;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float yaw = bow * t + b.range(-.05f, .05f);
            Vec3 d = normalize(axis + across * yaw + up * (rise + curl * t * t + b.range(-.08f, .08f)));
            p += d * (reach / steps);
            p.z = std::max(p.z, .10f + .1f * t);
            float size = std::max(.0030f, width * std::pow(1 - .93f * t, .85f));
            node = tree.add_node({p, size, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.05f, .85f, t) * (.72f + .28f * level);
            if (j == steps) {
                spray(joint, p - d * .05f, d + up * .10f, 1.05f * fine, 1, .3f);
                continue;
            }
            float bare = reach > 1.2f ? .14f : .03f;
            if (t < bare) continue;
            // Fans overlap like shingles; the longest sit a third of the way out.
            float envelope = std::min(1.f, 1.35f * (1 - t) + .18f) * smoothstep(bare - .15f, bare + .2f, t);
            for (int k = 0; k < 2; ++k) {
                Seed branch = joint.child("side", k);
                Rng s(branch);
                if (s.chance(.07f)) continue;
                float hand = k ? 1.f : -1.f;
                float along = s.range(.62f, .95f);
                Vec3 v = normalize(across * hand + axis * along + up * (.7f * (rise + curl * t * t) + s.range(-.16f, .20f)));
                float len = std::min(1.1f, reach * s.range(.40f, .54f)) * envelope;
                if (len < .32f) spray(branch, p, v, fine * std::max(.42f, 2.6f * len), light, .35f);
                else fan(branch, node, v, len, light);
            }
            if (t > .15f && b.chance(.55f)) {
                float off = b.range(-.7f, .7f);
                spray(joint.child("dorsal"), p, d * .8f + across * off + up * b.range(.2f, .7f), .74f * fine, light, .6f);
            }
        }
    }

    void canopy() {
        float span = height - crown;
        float z = crown, z_end = std::min(height - .30f, top - .5f);
        for (int i = 0; z < z_end; ++i) {
            Seed key = seed.child("whorl", i);
            Rng r(key);
            float t = (z - crown) / span;
            int count = r.range_int(4, 6);
            float start = r.uniform() * kTwoPi;
            float power = r.range(.80f, 1.12f);
            float step = r.range(.30f, .46f) * (1 - .22f * t);
            for (int j = 0; j < count; ++j) {
                Seed limb = key.child("limb", j);
                Rng b(limb);
                float a = start + j * kTwoPi / count + b.range(-.16f, .16f);
                float shape = std::pow(1 - t, .84f) * (.88f + .12f * smoothstep(0, .08f, t));
                float reach = spread * shape * power * b.range(.74f, 1.15f) * (1 + .08f * std::cos(a - phase));
                bough(limb, std::min(z_end, z + b.range(-.07f, .07f)), a, std::max(.17f, reach), t);
            }
            // Weak interwhorl shoots fill the shaded gap behind each tier.
            int fill = r.range_int(2, 4);
            for (int j = 0; j < fill; ++j) {
                Seed limb = key.child("fill", j);
                Rng b(limb);
                float a = start + (j + b.uniform()) * kTwoPi / fill;
                float reach = spread * std::pow(1 - t, .92f) * b.range(.28f, .68f);
                bough(limb, std::min(z_end, z + step * b.range(.35f, .65f)), a, std::max(.12f, reach), t);
            }
            z += step;
        }
        if (top > .97f * height) apex();
        int stubs = int(crown * (4 + 3 * env.age));
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs;
            float reach = .06f + 1.1f * t * r.uniform();
            snag(key, crown * (.12f + .95f * t), phase + j * golden, reach, r.range(.004f, .009f) + .004f * reach);
        }
    }

    void apex() {
        Vec3 tip = pith(top);
        // The leader stands bare above the top whorl for most of its length.
        for (int j = 0; j < 3; ++j)
            spray(seed.child("leader", j), tip - up * (.02f + .10f * j), up + radial(j * golden) * .05f, .24f + .05f * j, 1, 3);
        for (int j = 0; j < 12; ++j)
            spray(seed.child("spire", j), tip - up * (.16f + .065f * j), up * .8f + radial(j * golden), .28f + .045f * j, 1, .1f);
        // Erect cones line the upper side of the topmost boughs, and shatter
        // there in early autumn.
        float ripening = smoothstep(.30f, .46f, env.season) * (1 - smoothstep(.84f, .95f, env.season));
        int crop = int(260 * env.age * ripening * fruit);
        for (int j = 0; j < crop; ++j) {
            Rng r(seed.child("cone", j));
            float down = .45f + .15f * height * std::pow(r.uniform(), .8f);
            float reach = spread * std::pow(down / (height - crown), .92f);
            float a = r.uniform() * kTwoPi, dist = reach * r.range(.25f, .95f);
            Vec3 q = pith(height - down) + radial(a) * dist + up * (.5f * dist + .02f);
            // Seat each cone on real wood rather than on the ideal envelope.
            float best = .20f;
            int seat = -1;
            for (int k = leader + 1; k < int(tree.nodes.size()); ++k) {
                float gap = length(tree.nodes[k].pos - q);
                if (tree.nodes[k].part == limbs && gap < best) best = gap, seat = k;
            }
            if (seat < 0) continue;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.8f, 1.2f));
            Vec3 tilt = r.unit_sphere() * .1f;
            Vec3 jog = radial(a + 1.6f) * r.range(-.03f, .03f);
            Vec3 foot = tree.nodes[seat].pos + jog + up * tree.nodes[seat].radius;
            out.instances[cone_id].add(upright(foot, up + tilt, a, r.range(.85f, 1.2f)), s);
        }
    }

    // Shade-tolerant seedlings wait for decades under the parent.
    void regeneration(int count, float inner, float outer) {
        auto wood = strands("Sapling stems", shoot_wood, sapling, Type::RoundBSpline);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("sapling", i);
            Rng r(key);
            float dist = lerpf(inner, outer, std::sqrt(r.uniform()));
            Vec3 foot = around(r, dist);
            if (r.chance(env.burn_severity)) continue;
            float tall = .25f + 1.1f * std::pow(r.uniform(), 1.8f);
            wood.add_strand({foot - up * .05f, foot + up * (.33f * tall), foot + up * (.7f * tall), foot + up * tall},
                            {.003f + .006f * tall, .0025f + .005f * tall, .004f, .002f}, r.range(-.4f, .3f));
            auto place = [&](float t, Vec3 d, float size) {
                InstanceState s;
                s.part_override = sapling;
                s.tint_scale = Vec3(r.range(.72f, 1.02f));
                s.snow = env.snow_load;
                int variant = r.range_int(0, fronds - 1);
                float roll = r.range(-.2f, .2f);
                out.instances[variant].add(planar(foot + up * (t * tall), d, roll, size), s);
            };
            place(.82f, up, .30f + .2f * tall);
            int tiers = 2 + int(tall * 5);
            for (int j = 0; j < tiers; ++j) {
                float t = (j + .4f) / tiers;
                for (int k = 0; k < 5; ++k) {
                    float a = j * .7f + k * kTwoPi / 5 + r.range(-.2f, .2f);
                    float size = r.range(.80f, 1.05f) * (.45f + .75f * tall) * (1 - .78f * t);
                    place(t, radial(a) + up * (.05f + .35f * t), std::max(.22f, size));
                }
            }
        }
        out.curves.push_back(std::move(wood));
    }

    // Spinulose wood fern: arching fronds, pinnae shortening to a point.
    void ferns(int count, float inner, float outer) {
        Prototype p;
        p.name = "Wood fern";
        p.curves.push_back(strands("Stipes", shoot_wood, grass, Type::RoundBSpline));
        p.curves.push_back(strands("Pinnae", mat_id(B::LiveGrass), grass));
        p.curves.push_back(strands("Withered pinnae", mat_id(B::DryGrass), grass));
        float cured = smoothstep(.70f, .86f, env.season) + (1 - smoothstep(.10f, .22f, env.season));
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("stipe", i));
            Vec3 d = radial(i * kTwoPi / 9 + r.range(-.25f, .25f)), side = cross(up, d);
            float len = r.range(.34f, .56f), arch = r.range(.7f, 1.1f);
            auto at = [&](float t) { return d * (len * (.12f + .78f * t) * t) + up * (len * (1.30f * t - .72f * arch * t * t)); };
            p.curves[0].add_strand({at(0) - up * .03f, at(.33f), at(.66f), at(1)}, {.0019f, .0016f, .0011f, .0004f}, r.range(-.4f, .4f));
            bool withered = r.chance(cured);
            for (int j = 0; j < 22; ++j) {
                float t = .20f + .79f * j / 22;
                Vec3 run = normalize(at(t + .02f) - at(t));
                float reach = len * .30f * std::pow(1 - t, .75f) * r.range(.9f, 1.08f);
                float tint = r.range(-.5f, .5f);
                for (float hand : {-1.f, 1.f}) {
                    Vec3 v = normalize(side * hand + run * .32f - up * .16f);
                    p.curves[withered ? 2 : 1].add_strand({at(t), at(t) + v * (.4f * reach), at(t) + v * reach},
                                                          {.0026f, .0043f, .0005f}, tint);
                }
            }
        }
        uint32_t id = prototype(std::move(p));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("fern", i));
            float dist = lerpf(inner, outer, r.uniform());
            Vec3 q = around(r, dist);
            // Colonies spread by rhizome, so the plants stand in drifts.
            float colony = 3 * gradient_noise(q * .42f + up * 9) + .6f * gradient_noise(q * 1.7f);
            if (!r.chance(colony + .12f - .5f * dist / outer - env.burn_severity)) continue;
            InstanceState s;
            float tone = r.range(.45f, .78f);
            s.tint_scale = Vec3{r.range(.80f, 1.12f), .92f, .62f} * tone;
            s.snow = env.snow_load;
            float roll = r.uniform() * kTwoPi;
            out.instances[id].add(upright(q, up, roll, r.range(.42f, .95f)), s);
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
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = h.ground_material;
        h.grass_density = .45f;
        rocks(12, 2.2f * spread, .36f);
        windfall(130, 2.1f * spread);
        Prototype cast;
        cast.name = "Needle cast";
        auto fallen = strands("Shed needles", straw, litter);
        auto flakes = strands("Shattered cone scales", scales, litter);
        for (int i = 0; i < 230; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .15f;
            Vec3 p{xy.x, xy.y, r.range(0, .006f)};
            Vec3 d = radial(r.uniform() * kTwoPi);
            float tint = r.range(-.95f, .55f), len = r.range(.015f, .025f);
            if (i < 9) flakes.add_strand({p, p + d * (.6f * len) + up * .002f}, {.002f, .0065f}, tint);
            else fallen.add_strand({p, p + d * len}, {.0009f, .0006f}, tint);
        }
        cast.curves.push_back(std::move(fallen));
        cast.curves.push_back(std::move(flakes));
        drift(prototype(std::move(cast)), 2600, 1.5f * spread);
        ferns(620, .7f * spread, 3.4f * spread);
        regeneration(11, 1.1f * spread, 3.1f * spread);
    }

    void grow() {
        sprays();
        cone();
        if (env.snow_load > 0) snow_pad({.15f, .08f, .04f});
        stem_axis();
        root_fan(6);
        canopy();
        bole(176, .011f);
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

    // Secondary axis carrying side sprays in the plane of its bough.
    void fan(Seed key, int parent, Vec3 dir, float reach, float light) {
        Rng r(key);
        Vec3 p = tree.nodes[parent].pos, side = normalize(cross(up, dir));
        float width = std::min(.55f * tree.nodes[parent].radius, .0035f + .0065f * reach);
        int steps = std::clamp(int(reach * fan_joints + .5f), 1, 6);
        int node = parent;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float veer = b.range(-.10f, .10f);
            dir = normalize(dir + side * veer + up * b.range(-.05f, .11f));
            Vec3 from = p;
            p += dir * (reach / steps);
            node = tree.add_node({p, std::max(.0025f, lerpf(width, .0025f, t)), node, limb_bark, limbs, 2, 1 - .8f * t});
            float bright = light * (.76f + .24f * t);
            if (j == steps) spray(joint, p - dir * .08f, dir + up * .1f, 1, bright, .35f);
            for (int k = 0; k < 2; ++k) {
                if (b.chance(.12f)) continue;
                float along = b.range(.55f, 1.05f);
                Vec3 v = dir * along + side * (k ? 1.f : -1.f) + up * b.range(-.22f, .34f);
                float size = (.62f + .3f * (1 - t)) * r.range(.85f, 1.15f);
                spray(joint.child("side", k), lerp(from, p, .5f), v, size, bright, .42f);
            }
        }
    }

    Vec3 ground(Vec3 p) const {
        p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed.child("ground"));
        return p;
    }

    // Point on the ground at a given distance from the bole.
    Vec3 around(Rng& r, float dist) const { return ground(radial(r.uniform() * kTwoPi) * dist); }

    void rocks(int count, float extent, float largest) {
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("stone", i);
            Rng r(key);
            float size = largest * (.18f + .82f * std::pow(r.uniform(), 2.4f));
            Vec3 p = around(r, radius * 1.9f + size + extent * std::sqrt(r.uniform()));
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
    out.asset_name = "balsam_fir";
    out.category = "vegetation.tree";
    BalsamFir(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("balsam_fir", "vegetation.tree", "Boreal balsam fir (Abies balsamea)", generate)
