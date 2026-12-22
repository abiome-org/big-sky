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

constexpr int fronds = 8;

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

struct BlackSpruce {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Flaky bole", "tree.trunk");
    PartId roots = out.register_part("Shallow roots", "tree.root");
    PartId limbs = out.register_part("Drooping branches", "tree.branch");
    PartId dead = out.register_part("Dead lower branches", "tree.deadwood");
    PartId twig = out.register_part("Shoots", "tree.twig");
    PartId foliage = out.register_part("Four-sided needles", "tree.foliage");
    PartId cones = out.register_part("Persistent cones", "tree.cone");
    PartId beard = out.register_part("Beard lichen", "tree.lichen");
    PartId litter = out.register_part("Needle cast and windfall", "ground.litter");
    PartId moss = out.register_part("Sphagnum hummocks", "ground.moss");
    PartId grass = out.register_part("Cottongrass", "ground.understory");
    PartId sapling = out.register_part("Layered stems", "vegetation.seedling");
    MaterialId bark, limb_bark, deadwood, shoot_wood, mature, flush, straw, scales, usnea, cotton;
    std::vector<Root> buttress;
    float height, top, radius, crown, spread, phase, density, fruit, club;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0, snow_id = 0;

    static constexpr float taper = .74f, butt_swell = .14f, flare_scale = .42f, flare_decay = .9f;
    static constexpr float sway_low = .0050f, sway_high = .0016f, root_depth = .5f, root_reach = 6.f;
    static constexpr float wood_density = 380;
    static constexpr int limb_sides = 9;

    BlackSpruce(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(12.4f, 15.6f) * (.68f + .48f * env.age)), 2, 28);
        float girth_ratio = r.range(.0122f, .0142f) * (.72f + .42f * env.age);
        radius = .5f * clampf(params.get_float("dbh", height * girth_ratio), .03f, .5f);
        float ratio = params.get_float("crown_ratio", r.range(.93f, .97f) - .17f * env.age);
        crown = height * (1 - clampf(ratio, .3f, .97f));
        spread = params.get_float("crown_radius", height * r.range(.074f, .086f));
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        fruit = clampf(params.get_float("cone_crop", 1), 0, 3);
        club = clampf(params.get_float("club_top", r.range(.8f, 1.1f)), 0, 1.5f);
        phase = r.uniform() * kTwoPi;
        // Thawing peat lets go of the shallow root plate, so few stand plumb.
        lean = radial(phase) * (height * (r.range(.012f, .034f) + .09f * env.wind_damage));
        top = height * (env.wind_damage > .7f ? 1 - .5f * (env.wind_damage - .35f) * (1 - crown / height) : 1);
        tree.name = "Picea mariana";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Black spruce bark";
        m.reflectance = Spectrum12{{.02771f, .03286f, .03933f, .04667f, .05506f, .06508f, .07825f, .09474f, .11354f,
                                    .14495f, .18234f, .22807f}};
        m.weathering_tint = {.062f, .056f, .047f};
        m.roughness = .92f;
        m.coat_roughness = .65f;
        m.bump_scale = 95;
        m.bump_strength = .6f;
        m.density_kg_m3 = 480;
        bark = lib.register_material(m);
        m.name = "Black spruce limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.074f, .058f, .044f}, .175f);
        limb_bark = lib.register_material(m);
        m.name = "Black spruce shoots";
        m.reflectance = Spectrum12::from_rgb_and_nir({.112f, .064f, .034f}, .24f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Grey branchwood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.118f, .110f, .098f}, .24f);
        deadwood = lib.register_material(m);

        // PIMA leaf optics from the species index. Stomatal wax on all four
        // faces gives the dusty blue-green of a muskeg horizon.
        Spectrum12 leaf{{.04346f, .04537f, .04771f, .11013f, .14389f, .0865f, .06195f, .04085f, .3199f, .51665f,
                         .52228f, .51412f}};
        Spectrum12 wax{{.046f, .048f, .047f, .033f, .020f, .018f, .016f, .015f, .010f, .006f, .005f, .004f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.0001f, .00028f, .00339f, .0450f, .0649f, .0306f, .0155f, .0017f, .28244f, .3844f, .37924f,
                            .37701f}};
        m.roughness = .56f;
        m.coat_weight = .10f;
        m.coat_roughness = .38f;
        m.weathering_tint = {.032f, .042f, .030f};
        auto needles = [&](const char* name, float gain, float bloom) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i)
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain : 1) + bloom * wax.v[i];
            return lib.register_material(m);
        };
        mature = needles("Black spruce needles", .40f, .30f);
        float spring = 1 - smoothstep(.04f, .22f, std::abs(env.season - .42f));
        flush = needles("Black spruce current growth", .54f + .30f * spring, .52f);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Shed spruce needles";
        m.reflectance = Spectrum12::from_rgb_and_nir({.118f, .068f, .036f}, .36f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Black spruce cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir({.074f, .049f, .037f}, .22f);
        m.bump_scale = 420;
        m.bump_strength = .12f;
        scales = lib.register_material(m);
        m = lib.get(mat_id(B::MossLichen));
        m.name = "Usnea and Bryoria";
        m.reflectance = Spectrum12::from_rgb_and_nir({.158f, .172f, .112f}, .38f);
        usnea = lib.register_material(m);
        m = lib.get(mat_id(B::DryGrass));
        m.name = "Cottongrass bristles";
        m.reflectance = Spectrum12::from_rgb_and_nir({.62f, .60f, .54f}, .66f);
        cotton = lib.register_material(m);
    }

    // Short, blunt needles bristle from every side of a downy shoot, each on
    // its own woody peg.
    void shoot(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, float old) const {
        Rng r(key);
        Basis f = Basis::from_normal(dir);
        float droop = r.range(-.02f, .16f);
        auto at = [&](float t) { return foot + (dir - up * (droop * t)) * (t * len); };
        p.curves[0].add_strand({foot, at(.35f), at(.7f), at(1)}, {.0022f, .0019f, .0016f, .0012f}, r.range(-.5f, .5f));
        int count = int(len * r.range(1550, 1850) * density);
        float turn = r.uniform() * kTwoPi;
        float split = r.range(.35f, .65f) * old;
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("needle", i));
            float t = (i + b.uniform()) / count;
            if (b.chance(.40f * old * (1 - smoothstep(0, .45f, t)))) continue;
            Vec3 side = normalize(f.to_world(radial(turn + i * golden + b.range(-.2f, .2f))) + up * .22f);
            float pitch = 1.12f - .62f * smoothstep(.86f, 1, t) + b.range(-.18f, .18f);
            Vec3 d = dir * std::cos(pitch) + side * std::sin(pitch);
            float size = b.range(.0085f, .0145f) * (1 - .22f * smoothstep(.88f, 1, t));
            float w = b.range(.00066f, .00084f);
            Vec3 q = at(t) + side * .0012f;
            bool dry = b.chance(old * .06f * (1 - t) * (1.35f - env.moisture));
            p.curves[dry ? 3 : t > split ? 2 : 1].add_strand({q, q + (d + dir * .12f) * size}, {w, w * .5f}, b.range(-.7f, .5f));
        }
    }

    // Untidy little branchlets: irregular side shoots hanging a little below
    // the axis, never the flat fans of a fir.
    void sprays() {
        for (int v = 0; v < fronds; ++v) {
            Prototype p;
            p.name = "Pendent branchlet " + std::to_string(v);
            p.curves.push_back(strands("Shoot axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Mature needles", mature, foliage));
            p.curves.push_back(strands("Current needles", flush, foliage));
            p.curves.push_back(strands("Senescent needles", straw, foliage));
            Seed key = seed.child("frond", v);
            Rng r(key);
            float len = r.range(.24f, .34f), sag = r.range(-.05f, .25f), veer = r.range(-.2f, .2f);
            auto at = [&](float t) { return Vec3{t * len, veer * len * t * t, -sag * len * t * (1.5f - t)}; };
            for (int j = 0; j < 3; ++j)
                shoot(p, key.child("axis", j), at(j / 3.f), normalize(at((j + 1) / 3.f) - at(j / 3.f)), len / 3, .9f - .4f * j);
            int arms = r.range_int(9, 13);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .08f + .80f * (j + b.uniform()) / arms;
                float yaw = (j % 2 ? 1.f : -1.f) * b.range(.55f, 1.15f);
                Vec3 d = normalize(radial(yaw) + up * b.range(-.50f, .34f));
                float reach = len * b.range(.26f, .52f) * (1.15f - .7f * t);
                shoot(p, arm, at(t), d, reach, .8f * (1 - t));
                if (reach < .06f || b.chance(.2f)) continue;
                Rng f(arm.child("fork"));
                float turn = yaw * f.range(.1f, .5f), pitch = f.range(-.3f, .3f);
                Vec3 e = normalize(radial(turn) + up * pitch);
                shoot(p, arm.child("fork"), at(t) + d * (.45f * reach), e, reach * f.range(.4f, .6f), .1f);
            }
            prototype(std::move(p));
        }
    }

    // Small, egg-shaped and all but sessile. They stay shut for years until a
    // fire opens them, turning from purple-brown to weathered grey.
    void cone() {
        float open = lerpf(.36f, .78f, smoothstep(.1f, .5f, env.burn_severity));
        ConeShape c{.026f, .0195f, .0105f, open, .24f, 44, .42f, 0};
        Prototype p;
        p.name = "Persistent ovoid cone";
        p.meshes.push_back(cone_scales(seed.child("cone"), c, scales, cones));
        auto stalk = strands("Peduncle", shoot_wood, cones, Type::RoundBSpline);
        stalk.add_strand({up * -.010f, up * -.006f, up * -.002f, up * .003f}, {.0014f, .0015f, .0018f, .0024f});
        p.curves.push_back(std::move(stalk));
        cone_id = prototype(std::move(p));
    }

    // Thin bark that sheds in small, curling, coin-sized flakes. Freshly
    // exposed patches are cinnamon; the rest has weathered nearly black.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * radius + up * z + Vec3{2.3f, 8.8f, phase};
        float old = (1 - smoothstep(.15f, .80f, z / height)) * (.50f + .70f * env.age);
        float warp = gradient_noise(q * Vec3{7, 7, 3});
        float fine = fbm(q * Vec3{70, 70, 45}, 3);
        Vec2 cell = worley_noise(q * Vec3{38, 38, 22} + Vec3(.45f * warp + .25f * fine));
        float gap = cell.y - cell.x;
        float flake = smoothstep(.02f, .22f, gap);
        // Each flake lifts at its lower edge, so relief is a tilted shingle.
        Vec3 g = q * Vec3{38, 38, 22};
        float tilt = gradient_noise(Vec3{std::floor(g.x), std::floor(g.y), std::floor(g.z)} * .73f + Vec3(.31f));
        float shade = saturate(.10f + .74f * flake + .22f * tilt + .26f * fine);
        Vec3 face = lerp({.066f, .054f, .043f}, {.106f, .092f, .076f}, saturate(.5f + 1.1f * warp + .9f * tilt));
        float fresh = smoothstep(.30f, .52f, tilt + .35f * warp);
        face = lerp(face, {.124f, .066f, .037f}, .7f * fresh);
        Vec3 rgb = lerp({.022f, .015f, .011f}, face, smoothstep(.12f, .70f, shade));
        Vec2 disc = worley_noise(q * Vec3{13, 13, 9} + Vec3(.3f * fine));
        float crust = (1 - smoothstep(.20f, .34f, disc.x)) * smoothstep(-.1f, .3f, gradient_noise(q * 3.f));
        rgb = lerp(rgb, {.176f, .188f, .152f}, .55f * crust);
        float collar = 1 - smoothstep(.02f, .34f + .3f * warp, z);
        rgb = lerp(rgb, {.050f, .068f, .020f}, .85f * collar * saturate(.5f + env.moisture + fine));
        float depth = std::min(.0065f, .11f * r) * (.35f + .65f * old);
        return {depth * (.8f * flake + .55f * tilt - .6f + .4f * fine), rgb, .09f + .12f * shade, shade};
    }

    // Short branches leave the stem level, hang under their own needles and
    // turn up again at the tip.
    void branch(Seed key, float z, float angle, float reach, float pitch, float vigour, bool club_shoot) {
        Rng r(key);
        int base = std::min(leader - 1, at_height(z));
        float width = std::min(.42f * tree.nodes[base].radius, .0040f + .0085f * reach);
        float exposed = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.035f + env.wind_damage * (.12f + .5f * exposed))) {
            snag(key.child("break"), z, angle, reach * r.range(.3f, .8f), width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float hang = pitch - .30f * env.snow_load + r.range(-.18f, .16f);
        float tipping = r.range(.55f, 1.15f) * (club_shoot ? .25f : 1), bow = r.range(-.4f, .4f);
        int steps = std::clamp(int(reach * 7.f + .5f), 2, 10);
        Vec3 p = tree.nodes[base].pos;
        int node = base;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float slope = hang * std::sin(kPi * std::min(1.f, .25f + .85f * t)) + tipping * t * t * t;
            float yaw = bow * t + b.range(-.12f, .12f);
            Vec3 d = normalize(axis + across * yaw + up * (slope + b.range(-.10f, .10f)));
            p += d * (reach / steps);
            float size = std::max(.0024f, width * std::pow(1 - .9f * t, .85f));
            node = tree.add_node({p, size, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.05f, .9f, t);
            if (j == steps) {
                spray(joint, p - d * .04f, d + up * .15f, vigour, 1, .8f);
                continue;
            }
            if (t < .10f) continue;
            for (int k = 0; k < 3; ++k) {
                if (b.chance(.12f)) continue;
                float along = b.range(.45f, 1.2f);
                Vec3 v = d * along + across * (k == 2 ? .2f : k ? 1.f : -1.f) + up * b.range(-.75f, .25f);
                spray(joint.child("side", k), p, v, vigour * b.range(.70f, 1.02f) * (1.08f - .35f * t), light, .8f);
            }
            if (b.chance(.65f)) spray(joint.child("dorsal"), p, d + up * b.range(-.2f, .8f), .8f * vigour, light, .8f);
        }
    }

    void canopy() {
        float span = height - crown;
        float head = std::min(.42f + .062f * height, .34f * span);
        float z = crown, z_end = std::min(height - .22f, top - .06f);
        for (int i = 0; z < z_end; ++i) {
            Seed key = seed.child("whorl", i);
            Rng r(key);
            float t = (z - crown) / span, down = height - z;
            // Red squirrels clip cone-laden twigs, which leaves a pinched neck
            // under a dense club of short shoots.
            float body = std::pow(1 - t, .70f) * (.60f + .40f * smoothstep(0, .16f, t));
            float neck = 1 - .34f * club * std::exp(-std::pow((down - 1.45f * head) / (.42f * head), 2.f));
            float knob = std::sqrt(std::max(0.f, 1 - std::pow((down - .80f * head) / (.74f * head), 2.f)));
            float reach = std::max(spread * body * neck * r.range(.62f, 1.12f), club * .50f * spread * knob);
            int count = down < head ? r.range_int(5, 7) : r.range_int(4, 6);
            if (down > head && r.chance(.10f)) count = 1;
            float start = r.uniform() * kTwoPi;
            for (int j = 0; j < count; ++j) {
                Seed limb = key.child("limb", j);
                Rng b(limb);
                float a = start + j * kTwoPi / count + b.range(-.4f, .4f);
                float pitch = down < head ? -.35f : lerpf(-.78f, -.32f, t);
                float len = reach * b.range(.66f, 1.22f) * (1 + .10f * std::cos(a - phase));
                // Shoots shorten towards the tip, which rounds off the club.
                float vigour = lerpf(.40f, 1.f, smoothstep(.10f, 1.f, down / head));
                branch(limb, std::min(z_end, z + b.range(-.06f, .06f)), a, std::max(.09f, len), pitch, vigour, down < head);
            }
            z += down < head ? r.range(.075f, .11f) : r.range(.12f, .21f);
        }
        if (top > .97f * height) apex(head);
        int stubs = int((crown + .25f * span) * (7 + 5 * env.age));
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs;
            float reach = .10f + .95f * spread * std::pow(t, .8f) * r.uniform();
            snag(key, .25f + (crown + .25f * span) * t, phase + j * golden, reach, r.range(.0030f, .0060f) + .003f * reach);
        }
    }

    void apex(float head) {
        Vec3 tip = pith(top);
        for (int j = 0; j < 3; ++j)
            spray(seed.child("leader", j), tip - up * (.02f + .10f * j), up + radial(j * golden) * .08f, .42f + .1f * j, 1, 3);
        for (int j = 0; j < 14; ++j)
            spray(seed.child("spire", j), tip - up * (.08f + .06f * j), up * (1.7f - .09f * j) + radial(j * golden), .40f + .035f * j, 1, .8f);
        // Clusters crowd the branches of the club, some of them decades old.
        std::vector<int> seats;
        for (int k = leader + 1; k < int(tree.nodes.size()); ++k)
            if (tree.nodes[k].part == limbs && height - tree.nodes[k].pos.z < 1.5f * head) seats.push_back(k);
        if (seats.empty()) return;
        int crop = int(72 * smoothstep(.12f, .7f, env.age) * fruit);
        for (int j = 0; j < crop; ++j) {
            Rng r(seed.child("cone cluster", j));
            const auto& n = tree.nodes[seats[r.range_int(0, int(seats.size()) - 1)]];
            int count = r.range_int(3, 8);
            for (int k = 0; k < count; ++k) {
                Vec3 around_twig = radial(k * golden + r.range(-.3f, .3f));
                Vec3 axis = normalize(around_twig + up * r.range(-1.3f, .25f));
                Vec3 jog = r.unit_sphere() * .028f;
                float tone = r.range(.65f, 1.25f);
                InstanceState s;
                s.tint_scale = lerp(Vec3{1.05f, .98f, 1.0f}, {.95f, 1.02f, 1.12f}, r.uniform()) * tone;
                s.snow = env.snow_load;
                float roll = r.uniform() * kTwoPi;
                out.instances[cone_id].add(upright(n.pos + jog + axis * (n.radius + .009f), axis, roll, r.range(.85f, 1.25f)), s);
            }
        }
    }

    // Lichen beards hang from the dead wood wherever fog drifts through.
    void beards() {
        auto wisps = strands("Lichen beards", usnea, beard);
        int id = 0;
        for (size_t i = leader + 1; i < tree.nodes.size(); ++i) {
            const auto& n = tree.nodes[i];
            if (n.part != dead || n.parent <= leader) continue;
            Rng r(seed.child("beard", id++));
            if (!r.chance(.55f * (.45f + env.moisture + .5f * env.age) * (1 - env.burn_severity))) continue;
            Vec3 from = tree.nodes[n.parent].pos;
            int count = r.range_int(3, 9);
            for (int k = 0; k < count; ++k) {
                Vec3 q = lerp(from, n.pos, r.uniform());
                Vec3 drift = r.unit_sphere() * .018f;
                float len = r.range(.03f, .13f);
                wisps.add_strand({q, q + drift - up * (.45f * len), q + drift * .6f - up * len}, {.0011f, .0009f, .0002f}, r.range(-.8f, .6f));
            }
        }
        if (!wisps.empty()) out.curves.push_back(std::move(wisps));
    }

    // Branches pressed into the moss take root and rise as a skirt of clones.
    void layering(int count, float inner, float outer) {
        auto wood = strands("Layered stems", limb_bark, sapling, Type::RoundBSpline);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("layer", i);
            Rng r(key);
            float dist = lerpf(inner, outer, std::pow(r.uniform(), 1.4f));
            Vec3 foot = around(r, dist);
            if (r.chance(env.burn_severity)) continue;
            float tall = .35f + 1.9f * std::pow(r.uniform(), 1.9f);
            Vec3 tilt = radial(r.uniform() * kTwoPi) * (.08f * tall);
            wood.add_strand({foot - up * .06f, foot + up * (.33f * tall), foot + up * (.7f * tall) + tilt * .6f, foot + up * tall + tilt},
                            {.003f + .007f * tall, .003f + .005f * tall, .004f, .002f}, r.range(-.4f, .3f));
            auto place = [&](float t, Vec3 d, float size) {
                InstanceState s;
                s.part_override = sapling;
                s.tint_scale = Vec3(r.range(.66f, 1.0f));
                s.snow = env.snow_load;
                int variant = r.range_int(0, fronds - 1);
                float roll = r.range(-.8f, .8f);
                out.instances[variant].add(planar(foot + up * (t * tall) + tilt * (t * t), d, roll, size), s);
            };
            place(.90f, up + tilt, .60f);
            int tiers = 3 + int(tall * 9);
            for (int j = 0; j < tiers; ++j) {
                float t = .06f + .88f * j / tiers;
                for (int k = 0; k < 4; ++k) {
                    float a = j * .8f + k * kTwoPi / 4 + r.range(-.4f, .4f);
                    float size = r.range(.75f, 1.1f) * (.60f + .30f * tall) * (1.05f - .6f * t);
                    place(t, radial(a) + up * (.5f * t - .12f), size);
                }
            }
        }
        out.curves.push_back(std::move(wood));
    }

    // Sphagnum builds soft, steep-sided cushions between the wet hollows.
    void hummocks(int count, float extent) {
        auto m = out.custom_materials.get(mat_id(B::MossLichen));
        MaterialId tint[3];
        const char* names[] = {"Green sphagnum", "Red sphagnum", "Fuscous sphagnum"};
        const Vec3 colour[] = {{.056f, .083f, .025f}, {.070f, .075f, .026f}, {.064f, .076f, .027f}};
        for (int i = 0; i < 3; ++i) {
            m.name = names[i];
            m.reflectance = Spectrum12::from_rgb_and_nir(colour[i], .38f);
            tint[i] = out.custom_materials.register_material(m);
        }
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("hummock", i);
            Rng r(key);
            float size = r.range(.35f, 1.05f);
            Vec3 p = around(r, i < 4 ? radius + .55f * size : radius + .3f + extent * std::sqrt(r.uniform()));
            RockOptions o;
            o.subdivisions = 4;
            o.fracture_planes = 0;
            o.ridge_strength = .05f;
            o.micro_roughness = .02f;
            o.flatten_bottom = 0;
            o.material = tint[r.range_int(0, 2)];
            o.part = moss;
            float ry = size * r.range(.65f, .95f), rz = size * r.range(.22f, .32f);
            Mesh h = geom_ops::make_displaced_rock(key, {size, ry, rz}, o);
            float tone = r.range(-.5f, .3f);
            for (size_t j = 0; j < h.positions.size(); ++j) {
                Vec3& v = h.positions[j];
                float tuftiness = gradient_noise(v * 9 + p * 3) + .8f * gradient_noise(v * 38);
                v += h.normals[j] * (.012f * tuftiness);
                v += p - up * (.60f * rz);
                h.attrs[j].height_above_ground = std::max(0.f, v.z - p.z);
                h.attrs[j].color_jitter = clampf(tone + .9f * tuftiness, -1, 1);
                h.attrs[j].ao = saturate(.8f + .5f * tuftiness);
                h.attrs[j].moisture = .4f * env.moisture;
            }
            geom_ops::compute_normals(h);
            store(std::move(h));
        }
    }

    // Tussocks of cottongrass, with their white heads in early summer.
    void cottongrass(int count, float inner, float outer) {
        Prototype p;
        p.name = "Cottongrass tussock";
        p.curves.push_back(strands("Blades", mat_id(B::LiveGrass), grass));
        p.curves.push_back(strands("Cured blades", mat_id(B::DryGrass), grass));
        p.curves.push_back(strands("Bristle heads", cotton, grass));
        float cured = .32f + .5f * smoothstep(.45f, .8f, env.season) - .2f * env.moisture;
        for (int i = 0; i < 170; ++i) {
            Rng r(seed.child("blade", i));
            Vec3 d = radial(i * golden);
            float arch = r.uniform();
            Vec3 foot = d * (.07f * arch) - up * .02f;
            float h = r.range(.13f, .30f);
            Vec3 bow = d * (.75f * arch * h);
            auto& set = p.curves[r.chance(cured + .35f * arch)];
            set.add_strand({foot, foot + up * (.6f * h) + bow * .25f, foot + up * ((1 - .5f * arch) * h) + bow}, {.0011f, .0010f, .0001f},
                           r.range(-.85f, .6f));
        }
        float bloom = smoothstep(.36f, .44f, env.season) * (1 - smoothstep(.62f, .72f, env.season));
        for (int i = 0; i < int(5 * bloom); ++i) {
            Rng r(seed.child("culm", i));
            Vec3 lean_out = radial(i * golden) * .07f;
            float h = r.range(.30f, .44f);
            Vec3 tip = lean_out + up * h;
            p.curves[0].add_strand({lean_out * .3f, lean_out * .6f + up * (.5f * h), tip}, {.0010f, .0009f, .0007f}, 0);
            for (int k = 0; k < 44; ++k) {
                Vec3 d = r.unit_sphere();
                float len = r.range(.010f, .018f);
                p.curves[2].add_strand({tip, tip + d * len - up * .004f}, {.0009f, .0004f}, r.range(-.2f, .3f));
            }
        }
        uint32_t id = prototype(std::move(p));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("tussock", i));
            float dist = lerpf(inner, outer, std::pow(r.uniform(), .8f));
            Vec3 q = around(r, dist);
            float patch = gradient_noise(q * .55f + up * 5);
            if (!r.chance(.42f + 1.5f * patch - .3f * dist / outer - env.burn_severity)) continue;
            InstanceState s;
            float tone = r.range(.55f, 1.f);
            s.tint_scale = Vec3{1.05f, .95f, .8f} * tone;
            s.snow = env.snow_load;
            float roll = r.uniform() * kTwoPi;
            out.instances[id].add(upright(q, up, roll, r.range(.5f, 1.15f)), s);
        }
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .55f * height;
        h.preferred_camera_dist = 1.45f * height;
        h.slope_deg = .8f;
        // Litter has to sit exactly on the patch, whose relief has a seed of
        // its own, so only the shared slope plane is used.
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::DampSoil);
        h.accent_radius = 1.2f;
        h.grass_density = .5f;
        hummocks(15, 3.f);
        windfall(80, 2.6f);
        Prototype cast;
        cast.name = "Needle cast";
        auto fallen = strands("Shed needles", straw, litter);
        for (int i = 0; i < 220; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .13f;
            Vec3 p{xy.x, xy.y, r.range(0, .006f)};
            Vec3 d = radial(r.uniform() * kTwoPi) * .012f;
            fallen.add_strand({p, p + d}, {.0008f, .0005f}, r.range(-.95f, .55f));
        }
        cast.curves.push_back(std::move(fallen));
        drift(prototype(std::move(cast)), 900, 1.5f);
        fallen_cones(int(60 * env.age * fruit), 1.4f, .0095f);
        cottongrass(380, .5f, 5.6f);
        layering(10, .5f, 3.6f);
    }

    void grow() {
        sprays();
        cone();
        if (env.snow_load > 0) snow_pad({.12f, .07f, .035f});
        stem_axis();
        root_fan(5);
        canopy();
        beards();
        bole(160, .0085f);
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
    out.asset_name = "black_spruce";
    out.category = "vegetation.tree";
    BlackSpruce(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("black_spruce", "vegetation.tree", "Club-topped muskeg black spruce (Picea mariana)", generate)
