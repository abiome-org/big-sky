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

struct Lodgepole {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Scaly bole", "tree.trunk");
    PartId roots = out.register_part("Lateral roots", "tree.root");
    PartId limbs = out.register_part("Boughs", "tree.branch");
    PartId dead = out.register_part("Self-pruned snags", "tree.deadwood");
    PartId twig = out.register_part("Shoots", "tree.twig");
    PartId foliage = out.register_part("Paired needles", "tree.foliage");
    PartId cones = out.register_part("Serotinous cones", "tree.cone");
    PartId litter = out.register_part("Needle cast and windfall", "ground.litter");
    PartId stones = out.register_part("Granite", "ground.rock");
    PartId grass = out.register_part("Elk sedge", "ground.understory");
    MaterialId bark, limb_bark, deadwood, shoot_wood, mature, flush, straw, scales;
    std::vector<Root> buttress;
    float height, top, radius, crown, spread, phase, density;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0, snow_id = 0;

    static constexpr float taper = .66f, butt_swell = .12f, flare_scale = .34f, flare_decay = .62f;
    static constexpr float wood_density = 380;

    Lodgepole(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(17.5f, 21.5f) * (.72f + .43f * env.age)), 4, 45);
        // Stand-grown poles stay slender: about 1.5 cm of diameter per metre.
        radius = .5f * clampf(params.get_float("dbh", height * r.range(.0165f, .0195f) * (.8f + .3f * env.age)), .06f, 1);
        float ratio = params.get_float("crown_ratio", r.range(.62f, .69f) - .1f * env.age);
        crown = height * (1 - clampf(ratio, .2f, .92f));
        spread = params.get_float("crown_radius", height * r.range(.092f, .108f));
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * (height * (r.range(.012f, .03f) + .10f * env.wind_damage));
        top = height * (env.wind_damage > .7f ? 1 - .55f * (env.wind_damage - .35f) * (1 - crown / height) : 1);
        tree.name = "Pinus contorta var. latifolia";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Lodgepole scales";
        m.reflectance = Spectrum12::from_rgb_and_nir({.115f, .082f, .058f}, .25f);
        m.weathering_tint = {.070f, .062f, .052f};
        m.roughness = .9f;
        m.coat_roughness = .6f;
        m.bump_scale = 95;
        m.bump_strength = .8f;
        m.density_kg_m3 = 410;
        bark = lib.register_material(m);
        m.name = "Lodgepole limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.118f, .088f, .064f}, .25f);
        limb_bark = lib.register_material(m);
        m.name = "Lodgepole shoots";
        m.reflectance = Spectrum12::from_rgb_and_nir({.125f, .078f, .042f}, .27f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Silvered snags";
        m.reflectance = Spectrum12::from_rgb_and_nir({.112f, .098f, .082f}, .25f);
        deadwood = lib.register_material(m);

        // PICO leaf optics from the species index. Dense foxtails hide about
        // half of the visible signal in their own shade.
        Spectrum12 leaf{{.03963f, .0425f, .04696f, .11254f, .14784f, .08994f, .06522f, .04346f, .33851f, .52559f,
                         .53084f, .52355f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00005f, .00015f, .0019f, .0439f, .0633f, .0297f, .0149f, .0016f, .2701f, .37139f, .36654f,
                            .36273f}};
        m.roughness = .56f;
        m.coat_weight = .08f;
        m.coat_roughness = .4f;
        m.weathering_tint = {.042f, .050f, .020f};
        auto needles = [&](const char* name, float gain, Vec3 hue) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i) {
                float tint = i < 3 ? hue.z : i < 5 ? hue.y : hue.x;
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain * tint : 1);
            }
            return lib.register_material(m);
        };
        mature = needles("Lodgepole needles", .49f, {1.02f, 1, .64f});
        float spring = 1 - smoothstep(.04f, .22f, std::abs(env.season - .38f));
        flush = needles("Lodgepole current growth", .62f + .3f * spring, {1.1f, 1, .6f});
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Shed lodgepole needles";
        m.reflectance = Spectrum12::from_rgb_and_nir({.185f, .102f, .042f}, .42f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Serotinous cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir({.165f, .112f, .066f}, .29f);
        m.bump_scale = 420;
        m.bump_strength = .3f;
        scales = lib.register_material(m);
    }

    // Two stiff needles share a sheath, part, and each twists about half a
    // turn. Six or more years are retained, which makes a dense foxtail.
    void foxtail(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, float old) const {
        Rng r(key);
        Vec3 wander = r.unit_sphere() * .10f;
        Vec3 bend = wander + up * r.range(.05f, .30f);
        auto at = [&](float t) { return foot + (dir + bend * t) * (t * len); };
        p.curves[0].add_strand({foot, at(.35f), at(.7f), at(1)}, {.0042f, .0036f, .0031f, .0022f}, r.range(-.6f, .4f));
        p.curves[4].add_strand({at(1), at(1) + dir * .007f, at(1) + dir * .017f}, {.0024f, .0036f, .0006f}, .4f);
        Basis f = Basis::from_normal(normalize(dir + bend * .5f));
        int count = int(len * r.range(640, 780) * density);
        float turn = r.uniform() * kTwoPi;
        float bare = old * r.range(.05f, .28f);
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("fascicle", i));
            float t = bare + (1 - bare) * (i + b.uniform()) / count;
            Vec3 side = f.to_world(radial(turn + i * golden + b.range(-.2f, .2f)));
            float spread_angle = 1.12f - .42f * t - .32f * smoothstep(.85f, 1, t) + b.range(-.2f, .2f);
            Vec3 d = f.normal * std::cos(spread_angle) + side * std::sin(spread_angle);
            Vec3 q = at(t) + side * .003f, sheath = q + d * .005f;
            float size = b.range(.040f, .062f) * (1 - .15f * smoothstep(.85f, 1, t));
            float w = b.range(.00062f, .00080f);
            Basis g = Basis::from_normal(d);
            float roll = b.uniform() * kTwoPi;
            float tint = b.range(-.7f, .45f) + .25f * t;
            bool dry = b.chance(old * (.08f + .22f * smoothstep(.58f, .75f, env.season)) * (1 - t) * (1.35f - env.moisture));
            auto& set = p.curves[dry ? 3 : t > .62f + .25f * old ? 2 : 1];
            for (int k = 0; k < 2; ++k) {
                float phi = roll + k * kPi;
                auto point = [&](float u) {
                    Vec3 part = g.to_world(radial(phi + 2.6f * u));
                    return sheath + d * (u * size) + part * (size * (.05f * u + .12f * u * u)) + side * (.10f * size * u * u);
                };
                set.add_strand({sheath, point(.35f), point(.7f), point(1)}, {w, w, w * .85f, .00012f}, tint);
            }
        }
    }

    // Branch ends turn up into a candelabrum of foxtails.
    void sprays() {
        for (int v = 0; v < fronds; ++v) {
            Prototype p;
            p.name = "Foxtail spray " + std::to_string(v);
            p.curves.push_back(strands("Shoot axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Mature needles", mature, foliage));
            p.curves.push_back(strands("Current needles", flush, foliage));
            p.curves.push_back(strands("Third-year needles", straw, foliage));
            p.curves.push_back(strands("Resinous buds", scales, twig, Type::RoundBSpline));
            Seed key = seed.child("frond", v);
            Rng r(key);
            float len = r.range(.17f, .25f), lift = r.range(.1f, .4f);
            Vec3 tip{len, len * r.range(-.15f, .15f), len * lift};
            p.curves[0].add_strand({{}, tip * .4f, tip * .7f, tip}, {.0065f, .0056f, .005f, .0044f});
            foxtail(p, key.child("inner"), tip * .2f, normalize(tip), .8f * len, 1);
            foxtail(p, key.child("apex"), tip, normalize(tip + up * (.35f * len)), r.range(.17f, .26f), .2f);
            int arms = r.range_int(3, 6);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .3f + .68f * (j + b.uniform()) / arms;
                float yaw = (j % 2 ? 1.f : -1.f) * b.range(.55f, 1.15f);
                Vec3 d = normalize(radial(yaw) + up * b.range(-.05f, .75f));
                foxtail(p, arm, tip * t, d, b.range(.12f, .22f), .5f * (1 - t));
            }
            prototype(std::move(p));
        }
    }

    // Small, hard and lopsided. Resin keeps the scales shut for decades.
    void cone() {
        ConeShape c{.044f, .030f, .0105f, .50f, .55f, 74, .42f};
        Prototype p;
        p.name = "Closed serotinous cone";
        Mesh m = cone_scales(seed.child("cone"), c, scales, cones);
        for (auto& q : m.positions) q.x += .006f * std::sin(q.z / c.length * kPi) + .08f * std::max(0.f, q.x);
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        cone_id = prototype(std::move(p));
    }

    // Thin scales a few centimetres across. Where one has just been shed the
    // orange-brown layer shows for a year or two.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * radius + up * z + Vec3{5.3f, 2.9f, phase};
        float old = (1 - smoothstep(.25f, .9f, z / height)) * (.55f + .6f * env.age);
        float warp = gradient_noise(q * Vec3{9, 9, 3});
        float fine = fbm(q * Vec3{70, 70, 34}, 3);
        Vec2 cell = worley_noise(q * Vec3{31, 31, 13} + Vec3(.5f * warp + .2f * fine));
        float scale = smoothstep(.02f, .20f, cell.y - cell.x);
        Vec2 plate = worley_noise(q * Vec3{12, 12, 3.4f} + Vec3(.4f * warp));
        float seam = 1 - smoothstep(.01f, .10f, plate.y - plate.x);
        float shade = saturate(.24f + .76f * scale - .38f * seam * old + .28f * fine);
        float fresh = smoothstep(.16f, .42f, gradient_noise(q * Vec3{17, 17, 8}) + .3f * warp) * scale;
        Vec3 rgb = lerp({.034f, .023f, .016f}, {.142f, .106f, .078f}, shade);
        rgb = lerp(rgb, {.168f, .084f, .042f}, .62f * fresh);
        rgb = lerp(Vec3{.150f, .096f, .056f} * (1 + .4f * fine), rgb, smoothstep(.08f, .4f, old));
        float lichen = smoothstep(.24f, .52f, gradient_noise(q * Vec3{8, 8, 5} + up * 9) + .25f * fine + .12f * d.y);
        rgb = lerp(rgb, {.135f, .145f, .100f}, .5f * lichen * env.weathering);
        float depth = std::min(.007f, .05f * r);
        return {depth * (scale - .6f + .5f * fine - 1.1f * seam * old), rgb, .10f + .17f * shade, shade};
    }

    void bough(Seed key, float z, float angle, float reach) {
        Rng r(key);
        float level = saturate((z - crown) / (height - crown));
        int base = std::min(leader - 1, at_height(z));
        float width = std::min(.42f * tree.nodes[base].radius, .005f + .0105f * reach);
        float exposed = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.05f + env.wind_damage * (.12f + .5f * exposed))) {
            snag(key.child("break"), z, angle, reach * r.range(.3f, .8f), width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float rise = lerpf(-.12f, .85f, level) + r.range(-.22f, .22f) - .35f * env.snow_load;
        float curl = r.range(.45f, 1.15f) * (1 - .4f * level);
        float sweep = r.range(-.45f, .45f);
        int steps = std::clamp(int(reach * 5.5f + 1), 2, 14);
        Vec3 p = tree.nodes[base].pos;
        int node = base;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float yaw = b.range(-.2f, .2f);
            Vec3 d = normalize(axis + across * (sweep * t + yaw) + up * (rise + curl * t * t + b.range(-.16f, .16f)));
            p += d * (reach / steps);
            node = tree.add_node({p, std::max(.0042f, width * (1 - .75f * t)), node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(0, .8f, t) * (.72f + .28f * level);
            if (j == steps) {
                spray(joint, p - d * .06f, d, 1, 1);
                if (b.chance(.5f * env.age)) cone_whorl(joint.child("cones"), p - d * .1f, d);
                continue;
            }
            if (t < .22f && reach > .7f) continue;
            for (int k = 0; k < 2; ++k) {
                Seed branch = joint.child("side", k);
                Rng s(branch);
                if (s.chance(.24f)) continue;
                float hand = k ? 1.f : -1.f;
                float along = s.range(.4f, 1.2f);
                Vec3 v = normalize(across * hand + axis * along + up * (s.range(-.15f, .55f) + .4f * level));
                float len = reach * s.range(.2f, .5f) * (1.15f - .8f * t);
                if (len < .24f) {
                    spray(branch, p, v, s.range(.72f, 1), light);
                    continue;
                }
                Vec3 mid = p + v * (.55f * len), end = mid + normalize(v + up * .35f) * (.45f * len);
                int fork = tree.add_node({mid, .0062f, node, limb_bark, limbs, 2, .5f});
                tree.add_node({end, .0046f, fork, limb_bark, limbs, 2, .2f});
                spray(branch, end - v * .05f, v + up * .2f, 1, light);
                spray(branch.child("mid"), mid, v - across * (.7f * hand), s.range(.65f, .95f), .85f * light);
            }
        }
    }

    // Cones sit back along older wood in rings of two to four, pointing
    // towards the trunk.
    void cone_whorl(Seed key, Vec3 p, Vec3 dir) {
        Rng r(key);
        int count = r.range_int(2, 4);
        Basis f = Basis::from_normal(dir);
        for (int i = 0; i < count; ++i) {
            Vec3 side = f.to_world(radial(i * kTwoPi / count + r.range(-.4f, .4f)));
            InstanceState s;
            s.tint_scale = Vec3(r.range(.7f, 1.1f));
            out.instances[cone_id].add(upright(p + side * .007f, side - dir * .55f, 0, r.range(.85f, 1.15f)), s);
        }
    }

    void canopy() {
        float span = height - crown;
        float z = crown, z_end = std::min(height - .3f, top - .08f);
        for (int i = 0; z < z_end; ++i) {
            Seed key = seed.child("whorl", i);
            Rng r(key);
            float t = (z - crown) / span;
            int count = r.range_int(2, t < .15f ? 3 : 5);
            float start = r.uniform() * kTwoPi;
            float power = r.range(.55f, 1.2f);
            for (int j = 0; j < count; ++j) {
                Seed limb = key.child("limb", j);
                Rng b(limb);
                float a = start + j * kTwoPi / count + b.range(-.55f, .55f);
                float shape = (.62f + .38f * smoothstep(0, .3f, t)) * (1 - .84f * std::pow(t, 1.9f));
                float reach = spread * shape * power * b.range(.62f, 1.28f) * (1 + .16f * std::cos(a - phase));
                bough(limb, std::min(z_end, z + b.range(-.13f, .13f)), a, std::max(.2f, reach));
            }
            z += r.range(.2f, .46f) * (1 - .3f * t);
        }
        if (top > .97f * height) {
            Vec3 tip = pith(top);
            spray(seed.child("leader"), tip - up * .15f, up + radial(phase) * .05f, 1, 1, 3);
            for (int j = 0; j < 5; ++j)
                spray(seed.child("spire", j), tip - up * (.1f + .09f * j), up * .9f + radial(j * golden) * .6f, .8f, 1);
        }
        // Shade kills the lower whorls early, but the dry wood persists.
        int stubs = int(crown * (5 + 3 * env.age));
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs;
            float reach = .07f + spread * 1.15f * std::pow(t, .9f) * std::sqrt(r.uniform());
            float width = r.range(.0075f, .0125f) + .006f * reach;
            snag(key, crown * (.13f + 1.0f * t), phase + j * golden, reach, width);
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
        h.grass_density = .9f;
        rocks(9, 1.6f * spread);
        windfall(130, 2.1f * spread);
        Prototype cast;
        cast.name = "Needle cast";
        auto fallen = strands("Shed fascicles", straw, litter);
        auto flakes = strands("Bark scales", bark, litter);
        for (int i = 0; i < 120; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .17f;
            Vec3 p{xy.x, xy.y, r.range(0, .008f)};
            float a = r.uniform() * kTwoPi, len = r.range(.036f, .056f);
            if (i < 8) {
                float tone = r.range(-.9f, .5f);
                flakes.add_strand({p, p + radial(a) * r.range(.008f, .02f) + up * .002f}, {.005f, .003f}, tone);
                continue;
            }
            float open = r.range(.06f, .4f), tint = r.range(-.95f, .6f);
            fallen.add_strand({p, p + radial(a) * len}, {.0008f, .0003f}, tint);
            fallen.add_strand({p, p + radial(a + open) * len}, {.0008f, .0003f}, tint);
        }
        cast.curves.push_back(std::move(fallen));
        cast.curves.push_back(std::move(flakes));
        drift(prototype(std::move(cast)), 1900, 2.3f * spread);
        fallen_cones(int(70 * env.age), 1.7f * spread, .014f);
        tufts(520, radius + .5f, 3.2f * spread);
    }

    void grow() {
        sprays();
        cone();
        if (env.snow_load > 0) snow_pad();
        stem_axis();
        root_fan(5);
        canopy();
        bole(176);
        peel(int(1500 * env.weathering), {.010f, .026f}, {.012f, .04f}, .006f, .5f * height);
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
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "lodgepole_pine";
    out.category = "vegetation.tree";
    Lodgepole(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("lodgepole_pine", "vegetation.tree", "Stand-grown lodgepole pine (Pinus contorta)", generate)
