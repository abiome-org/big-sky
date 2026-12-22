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

struct SugarPine {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Plated bole", "tree.trunk");
    PartId roots = out.register_part("Lateral roots", "tree.root");
    PartId limbs = out.register_part("Outstretched limbs", "tree.branch");
    PartId dead = out.register_part("Broken limbs", "tree.deadwood");
    PartId twig = out.register_part("Shoots", "tree.twig");
    PartId foliage = out.register_part("Five-needle fascicles", "tree.foliage");
    PartId cones = out.register_part("Pendulous cones", "tree.cone");
    PartId litter = out.register_part("Needle cast and windfall", "ground.litter");
    PartId stones = out.register_part("Granite", "ground.rock");
    PartId grass = out.register_part("Bunchgrass", "ground.understory");
    MaterialId bark, limb_bark, deadwood, shoot_wood, mature, flush, straw, scales;
    std::vector<Root> buttress;
    float height, top, radius, crown, spread, phase, density, fruit;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0, snow_id = 0;

    static constexpr float taper = .64f, butt_swell = .13f, flare_scale = .30f, flare_decay = 1.5f;
    static constexpr float wood_density = 340;

    SugarPine(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(36, 42) * (.72f + .43f * env.age)), 8, 82);
        radius = .5f * clampf(params.get_float("dbh", height * r.range(.031f, .036f) * (.7f + .45f * env.age)), .15f, 3.5f);
        float ratio = params.get_float("crown_ratio", r.range(.66f, .72f) - .11f * env.age);
        crown = height * (1 - clampf(ratio, .25f, .92f));
        spread = params.get_float("crown_radius", height * r.range(.18f, .205f));
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        fruit = clampf(params.get_float("cone_crop", 1), 0, 3);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * (height * (r.range(.006f, .016f) + .05f * env.wind_damage));
        top = height * (env.wind_damage > .7f ? 1 - .5f * (env.wind_damage - .35f) * (1 - crown / height) : 1);
        tree.name = "Pinus lambertiana";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Sugar pine plates";
        m.reflectance = Spectrum12::from_rgb_and_nir({.138f, .070f, .043f}, .25f);
        m.weathering_tint = {.062f, .043f, .034f};
        m.roughness = .91f;
        m.coat_roughness = .65f;
        m.bump_scale = 52;
        m.bump_strength = 1.05f;
        m.density_kg_m3 = 350;
        bark = lib.register_material(m);
        m.name = "Sugar pine limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.104f, .079f, .063f}, .23f);
        limb_bark = lib.register_material(m);
        m.name = "Sugar pine shoots";
        m.reflectance = Spectrum12::from_rgb_and_nir({.122f, .080f, .052f}, .26f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Weathered heartwood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.148f, .124f, .100f}, .27f);
        deadwood = lib.register_material(m);

        // PILA leaf optics from the species index. White stomatal lines on
        // all three faces add a short-wavelength bloom to the green.
        Spectrum12 leaf{{.0409f, .04344f, .04531f, .09886f, .13043f, .07801f, .0563f, .04023f, .30848f, .4935f,
                         .49906f, .48374f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00005f, .00014f, .0019f, .045f, .065f, .0303f, .0151f, .0016f, .2857f, .40471f, .39952f,
                            .40191f}};
        m.roughness = .55f;
        m.coat_weight = .08f;
        m.coat_roughness = .4f;
        m.weathering_tint = {.036f, .048f, .026f};
        auto needles = [&](const char* name, float gain, Vec3 hue) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i) {
                float tint = i < 3 ? hue.z : i < 5 ? hue.y : hue.x;
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain * tint : 1);
            }
            return lib.register_material(m);
        };
        mature = needles("Sugar pine needles", .56f, {.92f, 1, .92f});
        float spring = 1 - smoothstep(.04f, .22f, std::abs(env.season - .4f));
        flush = needles("Sugar pine current growth", .72f + .28f * spring, {.95f, 1, .95f});
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Shed sugar pine needles";
        m.reflectance = Spectrum12::from_rgb_and_nir({.175f, .102f, .048f}, .42f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Sugar pine cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir({.235f, .132f, .062f}, .36f);
        m.bump_scale = 140;
        m.bump_strength = .25f;
        scales = lib.register_material(m);
    }

    // Five slender needles leave a deciduous sheath together. They crowd the
    // last two or three years of growth, leaving the older wood bare.
    void tuft(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, float old) const {
        Rng r(key);
        Vec3 wander = r.unit_sphere() * .13f;
        Vec3 bend = wander + up * r.range(.05f, .32f);
        auto at = [&](float t) { return foot + (dir + bend * t) * (t * len); };
        p.curves[0].add_strand({foot, at(.35f), at(.7f), at(1)}, {.0046f, .004f, .0034f, .0024f}, r.range(-.6f, .4f));
        p.curves[4].add_strand({at(1), at(1) + dir * .006f, at(1) + dir * .014f}, {.0025f, .0036f, .0006f}, .4f);
        Basis f = Basis::from_normal(normalize(dir + bend * .5f));
        int count = int(len * r.range(400, 500) * density);
        float turn = r.uniform() * kTwoPi;
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("fascicle", i));
            float t = .1f + .9f * (i + b.uniform()) / count;
            Vec3 side = f.to_world(radial(turn + i * golden + b.range(-.2f, .2f)));
            float lean_out = 1.22f - .62f * t - .22f * smoothstep(.85f, 1, t) + b.range(-.2f, .2f);
            Vec3 d = f.normal * std::cos(lean_out) + side * std::sin(lean_out);
            Vec3 q = at(t) + side * .003f, sheath = q + d * .006f;
            float size = b.range(.068f, .102f) * (1 - .15f * smoothstep(.85f, 1, t));
            float w = b.range(.00058f, .00074f);
            Basis g = Basis::from_normal(d);
            float roll = b.uniform() * kTwoPi, tint = b.range(-.7f, .5f) + .2f * t;
            float limp = b.range(.03f, .16f);
            bool dry = b.chance(old * (.06f + .25f * smoothstep(.58f, .75f, env.season)) * (1 - t) * (1.35f - env.moisture));
            auto& set = p.curves[dry ? 3 : t > .55f + .3f * old ? 2 : 1];
            for (int k = 0; k < 5; ++k) {
                Vec3 splay = g.to_world(radial(roll + k * kTwoPi / 5));
                float open = b.range(.07f, .22f);
                auto point = [&](float u) {
                    return sheath + d * (u * size) + splay * (size * open * u * (.4f + .6f * u)) - up * (limp * size * u * u);
                };
                set.add_strand({sheath, point(.5f), point(1)}, {w, w * .95f, .0001f}, tint);
            }
        }
    }

    void sprays() {
        for (int v = 0; v < fronds; ++v) {
            Prototype p;
            p.name = "Limb-end spray " + std::to_string(v);
            p.curves.push_back(strands("Shoot axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Mature needles", mature, foliage));
            p.curves.push_back(strands("Current needles", flush, foliage));
            p.curves.push_back(strands("Senescent needles", straw, foliage));
            p.curves.push_back(strands("Buds", scales, twig, Type::RoundBSpline));
            Seed key = seed.child("frond", v);
            Rng r(key);
            float len = r.range(.26f, .40f), lift = r.range(-.05f, .25f);
            Vec3 tip{len, len * r.range(-.16f, .16f), len * lift};
            p.curves[0].add_strand({{}, tip * .4f, tip * .7f, tip}, {.0075f, .0064f, .0056f, .0048f});
            tuft(p, key.child("apex"), tip, normalize(tip + up * (.25f * len)), r.range(.14f, .21f), .3f);
            tuft(p, key.child("inner"), tip * .45f, normalize(tip), .55f * len, 1);
            int arms = r.range_int(4, 7);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .22f + .76f * (j + b.uniform()) / arms;
                float yaw = (j % 2 ? 1.f : -1.f) * b.range(.5f, 1.2f);
                Vec3 d = normalize(radial(yaw) + up * b.range(-.1f, .6f));
                float reach = b.range(.05f, .14f);
                Vec3 q = tip * t, e = q + d * reach;
                p.curves[0].add_strand({q, lerp(q, e, .5f), e}, {.0045f, .0042f, .004f});
                tuft(p, arm, e, normalize(d + up * .15f), b.range(.11f, .18f), .6f * (1 - t));
            }
            prototype(std::move(p));
        }
    }

    // The longest cone of any conifer. Rounded, thin-lipped scales stand
    // well open once the seed has flown.
    void cone() {
        ConeShape c{.42f, .108f, .044f, .86f, .22f, 118, .33f};
        Prototype p;
        p.name = "Sugar pine cone";
        p.meshes.push_back(cone_scales(seed.child("cone"), c, scales, cones));
        auto stalk = strands("Peduncle", shoot_wood, cones, Type::RoundBSpline);
        stalk.add_strand({up * -.10f, up * -.06f, up * -.02f, up * .03f}, {.006f, .0065f, .008f, .011f});
        p.curves.push_back(std::move(stalk));
        cone_id = prototype(std::move(p));
    }

    // Broad cinnamon plates part along dark vertical furrows and shed small
    // purplish scales from their faces.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * std::min(radius, 1.2f) + up * z + Vec3{1.7f, 8.3f, phase};
        float old = (1 - smoothstep(.22f, .78f, z / height)) * (.5f + .7f * env.age);
        float warp = gradient_noise(q * Vec3{3.4f, 3.4f, .9f});
        float fine = fbm(q * Vec3{36, 36, 15}, 3);
        Vec2 cell = worley_noise(q * Vec3{5.6f, 5.6f, 1.05f} + Vec3(.55f * warp + .10f * fine));
        float plate = smoothstep(.015f, .17f, cell.y - cell.x);
        Vec2 flake = worley_noise(q * Vec3{18, 18, 8.5f} + Vec3(.45f * fine + .4f * warp));
        float lamina = smoothstep(.01f, .16f, flake.y - flake.x);
        float step = gradient_noise(q * Vec3{10, 10, 5});
        float shade = saturate(.08f + .72f * plate + .24f * lamina * plate + .30f * fine);
        Vec3 face = lerp({.180f, .080f, .040f}, {.128f, .072f, .056f}, saturate(.5f + 1.5f * step));
        Vec3 rgb = lerp({.026f, .013f, .009f}, face, smoothstep(.12f, .8f, shade));
        float grey = smoothstep(.72f, 1.f, shade + .3f * warp) * .55f * env.weathering;
        rgb = lerp(rgb, {.138f, .100f, .080f}, grey);
        rgb = lerp(Vec3{.112f, .086f, .070f} * (1 + .5f * fine), rgb, smoothstep(.1f, .45f, old));
        float depth = std::min(.062f, .10f * r) * old + .002f;
        return {depth * (plate * (.85f + .4f * warp) - .68f + .2f * lamina * plate + .30f * fine + .16f * step), rgb,
                .09f + .19f * shade, shade};
    }

    void lateral(Seed key, int parent, Vec3 dir, float reach, float light) {
        Rng r(key);
        Vec3 p = tree.nodes[parent].pos;
        float width = std::min(.6f * tree.nodes[parent].radius, .006f + .011f * reach);
        float lift = r.range(.05f, .38f) - .3f * env.snow_load;
        int steps = std::clamp(int(reach * 3.2f + 1), 2, 8);
        int node = parent;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            Vec3 wander = b.unit_sphere() * .24f;
            dir = normalize(dir + wander + up * (lift * t - .07f));
            p += dir * (reach / steps);
            node = tree.add_node({p, std::max(.0045f, lerpf(width, .0045f, t)), node, limb_bark, limbs, 2, 1 - .8f * t});
            if (j == steps) spray(joint, p - dir * .06f, dir, 1, light);
            if (t < .35f) continue;
            float hand = j % 2 ? 1.f : -1.f;
            Vec3 d = normalize(dir * b.range(.5f, 1.2f) + cross(up, dir) * hand + up * (.1f * hand));
            spray(joint.child("side"), p, d, b.range(.75f, 1.05f), light);
            if (b.chance(.4f * density))
                spray(joint.child("other"), p, dir * .8f - cross(up, dir) * hand + up * .3f, .82f, light);
        }
    }

    // Great level limbs, forked and irregular, that carry foliage only on
    // their outer half and sag at the end under the weight of the cones.
    void bough(Seed key, float z, float angle, float reach) {
        Rng r(key);
        float level = saturate((z - crown) / (height - crown));
        int base = std::min(leader - 1, at_height(z));
        float width = std::min(.48f * tree.nodes[base].radius, .012f + .0165f * reach);
        float exposed = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.05f + env.wind_damage * (.12f + .5f * exposed))) {
            snag(key.child("break"), z, angle, reach * r.range(.12f, .42f), width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float rise = lerpf(-.20f, .34f, level * level) + r.range(-.13f, .15f) - .22f * env.snow_load;
        float arch = r.range(.08f, .30f), sweep = r.range(-.5f, .5f), wave = r.uniform() * kTwoPi;
        int steps = std::clamp(int(reach * 2.7f + 1), 3, 26);
        float laden = level > .34f && reach > 2.f ? fruit * env.age : 0;
        Vec3 p = tree.nodes[base].pos;
        int node = base;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float slope = rise + arch * std::cos(t * kPi) + .30f * smoothstep(.7f, 1, t) - (laden > 0 ? .22f * t : 0);
            float yaw = sweep * (t - .3f) + .16f * std::sin(5 * t + wave) + b.range(-.10f, .10f);
            Vec3 d = normalize(axis + across * yaw + up * (slope + b.range(-.11f, .11f)));
            p += d * (reach / steps);
            float size = std::max(.0055f, width * std::pow(1 - .92f * t, .8f));
            node = tree.add_node({p, size, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.1f, .85f, t) * (.8f + .2f * level);
            if (j == steps) {
                spray(joint, p - d * .08f, d, 1.05f, 1);
                spray(joint.child("a"), p - d * .15f, d + across * .7f, .95f, 1);
                spray(joint.child("b"), p - d * .15f, d - across * .7f, .95f, 1);
                if (b.chance(.85f * laden)) hang_cones(joint.child("cones"), p - d * .1f, d);
            }
            float bare = reach > 1.8f ? lerpf(.44f, .22f, level) : .12f;
            if (t < bare) continue;
            for (int k = 0; k < 2; ++k) {
                Seed branch = joint.child("side", k);
                Rng s(branch);
                if (s.chance(.24f)) continue;
                float hand = k ? 1.f : -1.f;
                float along = s.range(.35f, 1.25f);
                Vec3 v = normalize(across * hand + axis * along + up * (.4f * slope + s.range(-.15f, .28f)));
                float len = std::min(1.9f, reach * s.range(.2f, .42f)) * (1.25f - .85f * t);
                if (len < .35f) spray(branch, p, v, s.range(.75f, 1), light);
                else lateral(branch, node, v, len, light);
            }
            if (t > .45f && b.chance(.55f)) spray(joint.child("dorsal"), p, d + up * b.range(.3f, 1), .9f, light);
        }
    }

    void hang_cones(Seed key, Vec3 p, Vec3 dir) {
        Rng r(key);
        int count = r.chance(.45f) ? 2 : r.range_int(1, 3);
        for (int i = 0; i < count; ++i) {
            Vec3 off = radial(i * 2.3f + r.uniform()) * (count > 1 ? .07f : 0);
            Vec3 sway = r.unit_sphere() * .10f;
            InstanceState s;
            float tone = r.range(.75f, 1.12f);
            s.tint_scale = Vec3{1, r.range(.88f, 1.05f), .95f} * tone;
            float roll = r.uniform() * kTwoPi;
            out.instances[cone_id].add(upright(p + off - up * .09f, sway - up + dir * .06f, roll, r.range(.84f, 1.17f)), s);
        }
    }

    void canopy() {
        float span = height - crown;
        float z = crown, z_end = std::min(height - .6f, top - .1f);
        for (int i = 0; z < z_end; ++i) {
            Seed key = seed.child("whorl", i);
            Rng r(key);
            float t = (z - crown) / span;
            int count = r.range_int(2, t > .3f ? 5 : 3);
            float start = r.uniform() * kTwoPi;
            float power = r.range(.62f, 1.10f);
            for (int j = 0; j < count; ++j) {
                Seed limb = key.child("limb", j);
                Rng b(limb);
                float a = start + j * kTwoPi / count + b.range(-.5f, .5f);
                // Widest at two thirds of the crown, then a blunt top.
                float shape = (.58f + .42f * smoothstep(0, .5f, t)) * (1 - .86f * std::pow(t, 3.2f));
                float reach = spread * shape * power * b.range(.55f, 1.12f);
                if (b.chance(.16f)) reach = spread * shape * b.range(1.05f, 1.32f);
                reach *= 1 + .15f * std::cos(a - phase);
                bough(limb, std::min(z_end, z + b.range(-.25f, .25f)), a, std::max(.5f, reach));
            }
            z += r.range(.62f, 1.25f) * (1 - .45f * t);
        }
        if (top > .97f * height) {
            Vec3 tip = pith(top);
            spray(seed.child("leader"), tip - up * .2f, up + radial(phase) * .1f, 1, 1, 3);
            for (int j = 0; j < 8; ++j)
                spray(seed.child("spire", j), tip - up * (.1f + .09f * j), up * .7f + radial(j * golden) * .8f, 1, 1);
        }
        int stubs = int(crown * (.8f + .5f * env.age));
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs;
            float reach = .08f + 2.6f * std::pow(t, 3.f) * r.uniform();
            reach *= std::min(1.f, height / 25);
            float width = r.range(.014f, .030f) + .008f * reach;
            snag(key, crown * (.3f + .8f * t), phase + j * golden, reach, width);
        }
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .5f * height;
        h.preferred_camera_dist = 1.45f * height;
        h.slope_deg = 4;
        // Litter has to sit exactly on the patch, whose relief has a seed of
        // its own, so only the shared slope plane is used.
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::PineDuffLitter);
        h.accent_radius = .5f * spread;
        h.grass_density = .7f;
        rocks(16, 1.1f * spread);
        windfall(170, 1.1f * spread);
        Prototype cast;
        cast.name = "Needle cast";
        auto fallen = strands("Shed fascicles", straw, litter);
        auto flakes = strands("Bark scales", bark, litter);
        for (int i = 0; i < 56; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .19f;
            Vec3 p{xy.x, xy.y, r.range(0, .01f)};
            float a = r.uniform() * kTwoPi, len = r.range(.06f, .092f);
            if (i < 7) {
                float tone = r.range(-.9f, .5f);
                flakes.add_strand({p, p + radial(a) * r.range(.014f, .04f) + up * .003f}, {.008f, .005f}, tone);
                continue;
            }
            float tint = r.range(-.95f, .6f);
            for (int k = 0; k < 5; ++k)
                fallen.add_strand({p, p + radial(a + k * .09f) * len + up * r.range(0, .006f)}, {.0008f, .0003f}, tint);
        }
        cast.curves.push_back(std::move(fallen));
        cast.curves.push_back(std::move(flakes));
        drift(prototype(std::move(cast)), 3400, 1.3f * spread);
        fallen_cones(int(24 * env.age * fruit), .95f * spread, .052f);
        tufts(420, radius + .8f, 1.4f * spread);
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
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "sugar_pine";
    out.category = "vegetation.tree";
    SugarPine(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("sugar_pine", "vegetation.tree", "Old Sierra sugar pine (Pinus lambertiana)", generate)
