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

struct WhitePine {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Plated bole", "tree.trunk");
    PartId roots = out.register_part("Lateral roots", "tree.root");
    PartId limbs = out.register_part("Tiered limbs", "tree.branch");
    PartId dead = out.register_part("Broken limbs", "tree.deadwood");
    PartId twig = out.register_part("Shoots", "tree.twig");
    PartId foliage = out.register_part("Five-needle fascicles", "tree.foliage");
    PartId cones = out.register_part("Curved seed cones", "tree.cone");
    PartId litter = out.register_part("Needle cast and windfall", "ground.litter");
    PartId stones = out.register_part("Glacial erratics", "ground.rock");
    PartId grass = out.register_part("Woodland sedge", "ground.understory");
    PartId sapling = out.register_part("White pine regeneration", "vegetation.seedling");
    MaterialId bark, limb_bark, deadwood, shoot_wood, mature, flush, straw, scales, resin;
    std::vector<Root> buttress;
    float height, top, radius, crown, spread, phase, lee, sweep, density, fruit;
    Vec3 lean, wind;
    int leader = 0;
    uint32_t cone_id = 0, snow_id = 0;

    static constexpr float taper = .66f, butt_swell = .12f, flare_scale = .30f, flare_decay = 1.35f;
    static constexpr float sway_low = .0035f, sway_high = .0012f, root_depth = .65f, root_reach = 3.6f;
    static constexpr float wood_density = 340;
    static constexpr int limb_sides = 15;

    WhitePine(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(28.5f, 33.5f) * (.70f + .44f * env.age)), 5, 55);
        float girth_ratio = r.range(.0245f, .0280f) * (.7f + .45f * env.age);
        radius = .5f * clampf(params.get_float("dbh", height * girth_ratio), .08f, 1.9f);
        float ratio = params.get_float("crown_ratio", r.range(.77f, .82f) - .14f * env.age);
        crown = height * (1 - clampf(ratio, .25f, .92f));
        spread = params.get_float("crown_radius", height * r.range(.205f, .228f));
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        fruit = clampf(params.get_float("cone_crop", 1), 0, 3);
        sweep = saturate(params.get_float("wind_sweep", r.range(.6f, .85f)));
        phase = r.uniform() * kTwoPi;
        lee = deg_to_rad(params.get_float("lee_azimuth", 12 + r.range(-18, 18)));
        wind = radial(lee);
        lean = wind * (height * (r.range(.014f, .026f) + .05f * env.wind_damage));
        top = height * (env.wind_damage > .7f ? 1 - .5f * (env.wind_damage - .35f) * (1 - crown / height) : 1);
        tree.name = "Pinus strobus";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "White pine plates";
        m.reflectance = Spectrum12::from_rgb_and_nir({.118f, .101f, .086f}, .178f);
        m.weathering_tint = {.066f, .060f, .051f};
        m.roughness = .93f;
        m.coat_roughness = .65f;
        m.bump_scale = 60;
        m.bump_strength = .95f;
        m.density_kg_m3 = 340;
        bark = lib.register_material(m);
        m.name = "White pine limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.096f, .088f, .073f}, .19f);
        m.bump_strength = .5f;
        limb_bark = lib.register_material(m);
        m.name = "White pine shoots";
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .098f, .060f}, .26f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Silvered branchwood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.152f, .137f, .117f}, .27f);
        deadwood = lib.register_material(m);

        // PIST leaf optics from the species index. White stomatal lines on
        // the two inner faces scatter mostly at short wavelengths, which is
        // what turns the crown blue-green.
        Spectrum12 leaf{{.04089f, .04341f, .04491f, .09358f, .12411f, .07398f, .05392f, .03993f, .30138f, .49009f,
                         .49567f, .48061f}};
        Spectrum12 stomata{{.030f, .032f, .031f, .024f, .016f, .013f, .012f, .011f, .008f, .005f, .004f, .003f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00009f, .0002f, .00289f, .0560f, .0816f, .0374f, .0183f, .0018f, .2896f, .41603f, .41077f,
                            .41367f}};
        m.roughness = .52f;
        m.coat_weight = .12f;
        m.coat_roughness = .34f;
        m.weathering_tint = {.036f, .050f, .034f};
        auto needles = [&](const char* name, float gain, float bloom) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i)
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain : 1) + bloom * stomata.v[i];
            return lib.register_material(m);
        };
        mature = needles("White pine needles", .58f, .62f);
        float spring = 1 - smoothstep(.04f, .22f, std::abs(env.season - .4f));
        flush = needles("White pine current growth", .76f + .26f * spring, .85f);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Shed white pine needles";
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .102f, .064f}, .38f);
        straw = lib.register_material(m);
        // Cones hang green through their second summer, then open tan.
        float ripe = smoothstep(.58f, .74f, env.season);
        m = lib.get(mat_id(B::PineCone));
        m.name = "White pine cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp({.105f, .112f, .048f}, {.188f, .116f, .066f}, ripe), .34f);
        m.bump_scale = 170;
        m.bump_strength = .22f;
        scales = lib.register_material(m);
        m = lib.get(mat_id(B::DefaultNeutral));
        m.name = "Dried resin";
        m.reflectance = Spectrum12::from_rgb_and_nir({.56f, .53f, .44f}, .62f);
        m.roughness = .38f;
        m.coat_weight = .4f;
        resin = lib.register_material(m);
    }

    // Five limp needles leave a sheath that is shed in the first autumn. They
    // are held only two years, so all the foliage rides on the last shoots.
    void tuft(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, float old) const {
        Rng r(key);
        Vec3 wander = r.unit_sphere() * .10f;
        Vec3 bend = wander + up * r.range(.10f, .34f);
        auto at = [&](float t) { return foot + (dir + bend * t) * (t * len); };
        p.curves[0].add_strand({foot, at(.35f), at(.7f), at(1)}, {.0032f, .0028f, .0024f, .0017f}, r.range(-.6f, .4f));
        p.curves[4].add_strand({at(1), at(1) + dir * .005f, at(1) + dir * .012f}, {.0018f, .0027f, .0005f}, .3f);
        Basis f = Basis::from_normal(normalize(dir + bend * .5f));
        int count = int(len * r.range(330, 420) * density);
        float turn = r.uniform() * kTwoPi;
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("fascicle", i));
            float t = .06f + .94f * (i + b.uniform()) / count;
            Vec3 side = f.to_world(radial(turn + i * golden + b.range(-.25f, .25f)));
            float open = 1.12f - .55f * t - .26f * smoothstep(.8f, 1, t) + b.range(-.24f, .24f);
            Vec3 d = f.normal * std::cos(open) + side * std::sin(open);
            Vec3 q = at(t) + side * .002f;
            float size = b.range(.076f, .122f) * (1 - .16f * smoothstep(.85f, 1, t));
            float w = b.range(.00046f, .00060f);
            Basis g = Basis::from_normal(d);
            float roll = b.uniform() * kTwoPi, tint = b.range(-.7f, .5f) + .2f * t;
            float limp = b.range(.10f, .34f);
            bool dry = b.chance(old * (.05f + .32f * smoothstep(.62f, .78f, env.season)) * (1 - t) * (1.35f - env.moisture));
            auto& set = p.curves[dry ? 3 : t > .5f + .35f * old ? 2 : 1];
            for (int k = 0; k < 5; ++k) {
                Vec3 splay = g.to_world(radial(roll + k * kTwoPi / 5));
                float fan = b.range(.08f, .26f);
                auto point = [&](float u) {
                    return q + d * (u * size) + splay * (size * fan * u * (.4f + .6f * u)) - up * (limp * size * u * u);
                };
                set.add_strand({q, point(.5f), point(1)}, {w, w * .95f, .0001f}, tint);
            }
        }
    }

    // A plume: flat on its underside, with every shoot turned up and forward
    // so the needles stand clear of the plane of the branch.
    void sprays() {
        for (int v = 0; v < fronds; ++v) {
            Prototype p;
            p.name = "Feathery plume " + std::to_string(v);
            p.curves.push_back(strands("Shoot axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Second-year needles", mature, foliage));
            p.curves.push_back(strands("Current needles", flush, foliage));
            p.curves.push_back(strands("Senescent needles", straw, foliage));
            p.curves.push_back(strands("Buds", scales, twig, Type::RoundBSpline));
            Seed key = seed.child("frond", v);
            Rng r(key);
            float len = r.range(.40f, .62f), lift = r.range(-.02f, .22f), veer = r.range(-.14f, .14f);
            auto at = [&](float t) { return Vec3{t * len, veer * len * t * t, lift * len * t * t}; };
            p.curves[0].add_strand({{}, at(.35f), at(.7f), at(1)}, {.0062f, .0052f, .0042f, .0034f});
            Vec3 end = normalize(at(1) - at(.8f));
            tuft(p, key.child("apex"), at(1), normalize(end + up * .16f), r.range(.13f, .19f), .3f);
            int arms = r.range_int(6, 9);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .16f + .80f * (j + b.uniform()) / arms;
                float hand = j % 2 ? 1.f : -1.f;
                float yaw = hand * b.range(.35f, .95f);
                Vec3 d = normalize(radial(yaw) + up * b.range(.04f, .52f));
                float reach = b.range(.05f, .17f) * (1.2f - .6f * t);
                Vec3 q = at(t), e = q + d * reach;
                p.curves[0].add_strand({q, lerp(q, e, .5f), e}, {.0036f, .0034f, .0032f});
                tuft(p, arm, e, normalize(d + up * .14f), b.range(.10f, .17f), .8f * (1 - t));
                if (j < 2 || !b.chance(.55f)) continue;
                Vec3 v2 = normalize(radial(yaw - hand * .7f) + up * b.range(.1f, .5f));
                tuft(p, arm.child("fork"), q + d * (.4f * reach), v2, b.range(.08f, .13f), .5f);
            }
            prototype(std::move(p));
        }
    }

    // Slender, stalked and curved like a banana. The few thin scales end in
    // a resin-whitened boss instead of a prickle.
    void cone() {
        constexpr float length = .152f, arc = .030f;
        constexpr int count = 66;
        float gape = lerpf(.30f, .74f, smoothstep(.60f, .76f, env.season));
        Prototype p;
        p.name = "Resinous seed cone";
        Mesh m;
        m.default_material = scales;
        m.default_part = cones;
        m.double_sided = true;
        auto beads = strands("Resin", resin, cones, Type::RoundBSpline);
        auto spine = [&](float t) { return Vec3{arc * 4 * t * (1 - t), 0, t * length}; };
        constexpr int core = 10;
        for (int j = 0; j <= core; ++j)
            for (int i = 0; i < 8; ++i) {
                float t = float(j) / core;
                m.positions.push_back(spine(t) + radial(i * kTwoPi / 8) * (.0052f * (1 - .7f * t)));
                SurfaceAttrs a;
                a.ao = .15f;
                a.color_jitter = -.8f;
                m.attrs.push_back(a);
                if (j == core) continue;
                uint32_t q = 8 * j + i, n = 8 * j + (i + 1) % 8;
                m.indices.insert(m.indices.end(), {q, n, n + 8, q, n + 8, q + 8});
            }
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("scale", i));
            float t = (i + .5f) / count;
            float bulge = std::pow(saturate(4 * t * (1 - t)), .30f) * (1.06f - .20f * t);
            Vec3 x = radial(i * golden + r.range(-.05f, .05f)), y = cross(up, x);
            float open = gape * r.range(.85f, 1.12f) * (1.1f - .4f * t);
            float len = .030f * (.55f + .45f * bulge), half = .0088f * (.5f + .5f * bulge);
            float tint = r.range(-.5f, .4f);
            Vec3 d = x * std::sin(open) + up * std::cos(open), n = cross(d, y);
            Vec3 foot = spine(.01f + .86f * t) + x * .003f;
            for (int j = 0; j <= 4; ++j) {
                float v = j / 4.f;
                for (int k = 0; k <= 4; ++k) {
                    float u = (k - 2) * .5f;
                    float thick = .0016f * smoothstep(.55f, 1, v) * (1 - u * u);
                    Vec3 q = foot + d * (len * v * (1 - .24f * u * u * v)) + y * (half * u * (.3f + .7f * std::sqrt(v)))
                           + n * (.18f * len * u * u * v - .10f * len * v * v - thick);
                    uint32_t id = m.positions.size();
                    m.positions.push_back(q);
                    SurfaceAttrs a;
                    a.ao = .18f + .82f * v;
                    a.color_jitter = clampf(tint - .5f + .95f * v, -1, 1);
                    m.attrs.push_back(a);
                    if (j && k) m.indices.insert(m.indices.end(), {id - 6, id - 5, id, id - 6, id, id - 1});
                }
            }
            Vec3 boss = foot + d * (len * .985f) - n * (.10f * len);
            float run = r.range(.002f, .008f);
            beads.add_strand({boss - y * .0025f, boss, boss + y * .002f}, {.0007f, .0013f, .0006f}, r.range(-.3f, .3f));
            if (r.chance(.4f)) beads.add_strand({boss, boss - d * run * .5f, boss - d * run}, {.0009f, .0010f, .0004f});
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        auto stalk = strands("Peduncle", shoot_wood, cones, Type::RoundBSpline);
        stalk.add_strand({{-.004f, 0, -.034f}, {-.002f, 0, -.018f}, {0, 0, -.004f}, {.002f, 0, .008f}},
                         {.0026f, .0028f, .0034f, .0045f});
        p.curves.push_back(std::move(stalk));
        p.curves.push_back(std::move(beads));
        cone_id = prototype(std::move(p));
    }

    // Broad flat-topped ridges run almost unbroken up the bole, parted by deep
    // interlacing furrows. Above mid-height the bark is thin, smooth and olive.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * std::min(radius, 1.f) + up * z + Vec3{5.3f, 2.9f, phase};
        float old = (1 - smoothstep(.16f, .66f, z / height)) * (.45f + .78f * env.age);
        float warp = gradient_noise(q * Vec3{4.2f, 4.2f, 1.1f});
        float fine = fbm(q * Vec3{38, 38, 13}, 3);
        // Two offset cell systems interlace: long furrows, then short cross
        // breaks that chop the ridges into blocks a hand wide.
        Vec2 cell = worley_noise(q * Vec3{7.2f, 7.2f, 1.05f} + Vec3(.55f * warp + .06f * fine));
        float ridge = smoothstep(.03f, .19f, cell.y - cell.x);
        Vec2 block = worley_noise(q * Vec3{7.4f, 7.4f, 5.6f} + Vec3(.35f * fine - .5f * warp));
        float split = 1 - smoothstep(.01f, .085f, block.y - block.x);
        float scale = gradient_noise(q * Vec3{24, 24, 11});
        float shade = saturate(.06f + .90f * ridge - .36f * split * ridge + .26f * fine + .12f * scale);
        Vec3 crest = lerp({.104f, .090f, .078f}, {.158f, .146f, .130f}, saturate(.45f + 1.1f * warp + .8f * scale));
        Vec3 wall = lerp({.020f, .014f, .011f}, {.082f, .056f, .040f}, smoothstep(.06f, .5f, shade));
        Vec3 rgb = lerp(wall, crest, smoothstep(.34f, .74f, shade));
        // Dust lichen paints the damp, shaded side of the lower ridges.
        float lichen = smoothstep(.14f, .46f, gradient_noise(q * Vec3{5, 5, 1.6f}) + .24f * d.y + .22f * fine);
        lichen *= (1 - smoothstep(.10f, .45f, z / height)) * shade;
        rgb = lerp(rgb, {.142f, .168f, .122f}, .62f * lichen * (.4f + env.moisture));
        float ring = smoothstep(.55f, .95f, std::sin(z * 9.5f + 1.7f * warp));
        Vec3 young = Vec3{.098f, .097f, .074f} * (1 + .45f * fine - .20f * ring);
        float plated = smoothstep(.08f, .42f, old);
        rgb = lerp(young, rgb, plated);
        float depth = std::min(.056f, .125f * r) * old;
        return {depth * (ridge * (.86f + .4f * warp) - .70f + .19f * fine - .24f * split * ridge + .09f * scale) + .002f * fine,
                rgb, .085f + .125f * shade, lerpf(.8f, shade, plated)};
    }

    // Weather from one quarter prunes the windward crown and combs what is
    // left downwind, more strongly the further a branch stands out.
    Vec3 comb(Vec3 dir, float t, float level) const {
        float push = sweep * (.18f + .55f * level) * t;
        return normalize(dir + wind * push);
    }

    void lateral(Seed key, int parent, Vec3 dir, float reach, float light, float level) {
        Rng r(key);
        Vec3 p = tree.nodes[parent].pos;
        float width = std::min(.58f * tree.nodes[parent].radius, .005f + .0095f * reach);
        float lift = r.range(.10f, .42f) - .34f * env.snow_load;
        int steps = std::clamp(int(reach * 3.f + 1), 2, 9);
        int node = parent;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            Vec3 wander = b.unit_sphere() * .15f;
            dir = normalize(comb(dir, .22f, level) + wander + up * (lift * t - .06f));
            p += dir * (reach / steps);
            node = tree.add_node({p, std::max(.0038f, lerpf(width, .0038f, t)), node, limb_bark, limbs, 2, 1 - .8f * t});
            Vec3 across = normalize(cross(up, dir));
            if (j == steps) spray(joint, p - dir * .08f, dir + up * .10f, 1.05f, light, .25f);
            if (t < .28f) continue;
            float hand = j % 2 ? 1.f : -1.f;
            for (int k = 0; k < 2; ++k) {
                if (b.chance(k ? .30f : .06f)) continue;
                float along = b.range(.75f, 1.35f), pitch = b.range(.02f, .34f);
                Vec3 v = dir * along + across * (k ? -hand : hand) + up * pitch;
                spray(joint.child("side", k), p, v, b.range(.72f, 1.02f), light, .3f);
            }
        }
    }

    // Limbs leave the bole at right angles and level off into broad shelves
    // with clear air between them. Only the ends turn up.
    void bough(Seed key, float z, float angle, float reach) {
        Rng r(key);
        float level = saturate((z - crown) / (height - crown));
        int base = std::min(leader - 1, at_height(z));
        float width = std::min(.50f * tree.nodes[base].radius, .010f + .0145f * reach);
        float exposed = .5f - .5f * std::cos(angle - lee);
        if (r.chance(.03f + .08f * sweep * exposed + env.wind_damage * (.12f + .5f * exposed))) {
            snag(key.child("break"), z, angle, reach * r.range(.14f, .5f), width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float rise = lerpf(.02f, .92f, std::pow(level, 1.9f)) + r.range(-.10f, .14f) - .20f * env.snow_load;
        float sag = r.range(.10f, .30f) * (1 - level), tipping = r.range(.35f, .75f);
        float bow = r.range(-.30f, .30f), wave = r.uniform() * kTwoPi;
        int steps = std::clamp(int(reach * 2.5f + 1), 3, 24);
        Vec3 p = tree.nodes[base].pos;
        int node = base;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float slope = rise * (1 - .45f * t) - sag * std::sin(kPi * std::min(1.f, 1.25f * t)) + tipping * t * t * t;
            float yaw = bow * (t - .3f) + .13f * std::sin(5 * t + wave) + b.range(-.10f, .10f);
            Vec3 d = comb(normalize(axis + across * yaw + up * (slope + b.range(-.09f, .09f))), t, level);
            p += d * (reach / steps);
            float size = std::max(.0052f, width * std::pow(1 - .92f * t, .8f));
            node = tree.add_node({p, size, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.1f, .85f, t) * (.78f + .22f * level);
            Vec3 side = normalize(cross(up, d));
            if (j == steps) {
                spray(joint, p - d * .1f, d + up * .1f, 1.12f, 1, .2f);
                spray(joint.child("a"), p - d * .2f, d + side * .6f + up * .1f, 1, 1, .2f);
                spray(joint.child("b"), p - d * .2f, d - side * .6f + up * .1f, 1, 1, .2f);
            }
            if (t > .45f && level > .42f && b.chance(.16f * fruit * env.age * level)) hang_cones(joint.child("cones"), p, d);
            float bare = reach > 1.8f ? lerpf(.36f, .16f, level) : .10f;
            if (t < bare) continue;
            for (int k = 0; k < 2; ++k) {
                Seed branch = joint.child("side", k);
                Rng s(branch);
                if (s.chance(.13f)) continue;
                float hand = k ? 1.f : -1.f;
                float along = s.range(.55f, 1.35f);
                Vec3 v = normalize(side * hand + d * along + up * s.range(-.06f, .22f));
                float len = std::min(2.3f, reach * s.range(.26f, .46f)) * (1.22f - .82f * t);
                if (len < .42f) spray(branch, p, v, s.range(.8f, 1.05f), light, .3f);
                else lateral(branch, node, v, len, light, level);
            }
            if (b.chance(.72f)) spray(joint.child("dorsal"), p, d + up * b.range(.25f, .75f), .92f, light, .4f);
        }
    }

    void hang_cones(Seed key, Vec3 p, Vec3 dir) {
        Rng r(key);
        int count = r.range_int(1, 3);
        for (int i = 0; i < count; ++i) {
            Vec3 off = radial(i * 2.3f + r.uniform()) * (count > 1 ? .035f : 0);
            Vec3 sway = r.unit_sphere() * .18f;
            float tone = r.range(.8f, 1.12f);
            InstanceState s;
            s.tint_scale = Vec3{1, r.range(.9f, 1.05f), .95f} * tone;
            float roll = r.uniform() * kTwoPi;
            out.instances[cone_id].add(upright(p + off - up * .035f, sway - up + dir * .12f, roll, r.range(.82f, 1.15f)), s);
        }
    }

    void canopy() {
        float span = height - crown;
        float z = crown, z_end = std::min(height - .5f, top - .1f);
        for (int i = 0; z < z_end; ++i) {
            Seed key = seed.child("whorl", i);
            Rng r(key);
            float t = (z - crown) / span;
            int count = r.range_int(t < .12f ? 2 : 3, 5);
            float start = r.uniform() * kTwoPi;
            float power = r.range(.54f, 1.14f);
            for (int j = 0; j < count; ++j) {
                Seed limb = key.child("limb", j);
                Rng b(limb);
                float a = start + j * kTwoPi / count + b.range(-.38f, .38f);
                float shape = (.62f + .38f * smoothstep(0, .30f, t)) * (1 - .82f * std::pow(t, 2.3f));
                float reach = spread * shape * power * b.range(.62f, 1.14f);
                if (b.chance(.10f)) reach = spread * shape * b.range(1.05f, 1.25f);
                reach *= 1 + .44f * sweep * std::cos(a - lee);
                bough(limb, std::min(z_end, z + b.range(-.12f, .12f)), a, std::max(.45f, reach));
            }
            z += r.range(.95f, 1.75f) * (1 - .52f * t) * std::min(1.f, height / 24);
        }
        if (top > .97f * height) {
            Vec3 tip = pith(top);
            spray(seed.child("leader"), tip - up * .25f, up + wind * (.3f * sweep), .95f, 1, 3);
            for (int j = 0; j < 9; ++j)
                spray(seed.child("spire", j), tip - up * (.15f + .11f * j), up * .85f + radial(j * golden) * .7f + wind * (.35f * sweep),
                      .95f, 1);
        }
        int stubs = int(crown * (1.3f + .8f * env.age));
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs;
            float reach = .07f + 2.4f * std::pow(t, 2.6f) * r.uniform();
            reach *= std::min(1.f, height / 25);
            float width = r.range(.012f, .024f) + .008f * reach;
            snag(key, crown * (.24f + .9f * t), phase + j * golden, reach, width);
        }
    }

    // Advance regeneration: whorled saplings a few years old, built from the
    // same plumes as the crown.
    void regeneration(int count, float inner, float outer) {
        auto wood = strands("Sapling stems", shoot_wood, sapling, Type::RoundBSpline);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("sapling", i);
            Rng r(key);
            float dist = lerpf(inner, outer, std::sqrt(r.uniform()));
            Vec3 foot = around(r, dist);
            if (r.chance(env.burn_severity)) continue;
            float tall = r.range(.35f, 1.25f);
            Vec3 tilt = radial(r.uniform() * kTwoPi) * (.07f * tall);
            wood.add_strand({foot - up * .06f, foot + up * (.33f * tall), foot + up * (.7f * tall) + tilt * .6f, foot + up * tall + tilt},
                            {.004f + .006f * tall, .003f + .005f * tall, .0045f, .003f}, r.range(-.4f, .3f));
            auto place = [&](Vec3 p, Vec3 d, float size) {
                InstanceState s;
                s.part_override = sapling;
                s.tint_scale = Vec3(r.range(.78f, 1.05f));
                s.snow = env.snow_load;
                int variant = r.range_int(0, fronds - 1);
                float roll = r.range(-.3f, .3f);
                out.instances[variant].add(planar(p, d, roll, size), s);
            };
            place(foot + up * (.72f * tall) + tilt * .65f, up + tilt, .42f + .16f * tall);
            int tiers = 1 + int(tall * 2.6f);
            for (int j = 0; j < tiers; ++j) {
                float t = (j + .6f) / (tiers + .3f);
                for (int k = 0; k < 4; ++k) {
                    float a = j * 1.1f + k * kTwoPi / 4 + r.range(-.3f, .3f);
                    float size = r.range(.75f, 1.f) * tall * (.95f - .6f * t);
                    place(foot + up * (t * tall) + tilt * t, radial(a) + up * (.18f + .4f * t), std::max(.32f, size));
                }
            }
        }
        out.curves.push_back(std::move(wood));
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
        h.accent_radius = .62f * spread;
        h.grass_density = .8f;
        rocks(13, 1.1f * spread, .42f);
        windfall(170, 1.2f * spread);
        Prototype cast;
        cast.name = "Needle cast";
        auto fallen = strands("Shed fascicles", straw, litter);
        auto flakes = strands("Bark scales", bark, litter);
        for (int i = 0; i < 60; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .19f;
            Vec3 p{xy.x, xy.y, r.range(0, .01f)};
            float a = r.uniform() * kTwoPi, len = r.range(.07f, .11f);
            float tint = r.range(-.95f, .6f);
            if (i < 6) {
                flakes.add_strand({p, p + radial(a) * (.3f * len) + up * .003f}, {.008f, .005f}, tint);
                continue;
            }
            for (int k = 0; k < 5; ++k)
                fallen.add_strand({p, p + radial(a + k * .10f) * len + up * r.range(0, .006f)}, {.0007f, .0003f}, tint);
        }
        cast.curves.push_back(std::move(fallen));
        cast.curves.push_back(std::move(flakes));
        drift(prototype(std::move(cast)), 4200, 1.45f * spread);
        fallen_cones(int(70 * env.age * fruit), spread, .018f);
        tufts("Pennsylvania sedge", 700, .6f * spread, 2.3f * spread, .27f, 0);
        regeneration(11, .45f * spread, 1.9f * spread);
    }

    void grow() {
        sprays();
        cone();
        if (env.snow_load > 0) snow_pad({.24f, .11f, .05f});
        stem_axis();
        root_fan(7);
        canopy();
        bole(272, .020f);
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
    out.asset_name = "eastern_white_pine";
    out.category = "vegetation.tree";
    WhitePine(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("eastern_white_pine", "vegetation.tree", "Wind-swept eastern white pine (Pinus strobus)", generate)
