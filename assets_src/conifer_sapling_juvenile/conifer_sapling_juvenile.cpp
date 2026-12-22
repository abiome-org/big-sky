#include "../broadleaf_sapling_juvenile/plant_kit.hpp"

namespace {
using namespace sierra;
using namespace sierra::plantkit;

constexpr int spray_forms = 4;

// Juvenile proportions. Needles are in metres, `flat` runs from needles all round the shoot (0) to two ranks (1).
struct Habit {
    std::string_view name;
    float needle, needle_radius, per_metre, flat;
    int whorl;             // branches of one year's whorl
    float interwhorl;      // odds of the weaker branches between whorls
    float rise_top, rise_low; // elevation of young and old branches in radians
    float spread;          // crown radius over height in full light
    float nod;             // droop of the leader
    Vec3 green, bark;
};
constexpr Habit habits[] = {
    {"douglas_fir", .024f, .00072f, 780, .45f, 5, .75f, .98f, .02f, .27f, .03f, {.034f, .062f, .022f}, {.118f, .108f, .082f}},
    {"fir", .027f, .00088f, 700, .85f, 5, .45f, .72f, -.04f, .25f, 0, {.032f, .058f, .028f}, {.185f, .182f, .160f}},
    {"spruce", .016f, .00068f, 980, .15f, 5, .80f, .80f, -.12f, .24f, 0, {.030f, .054f, .026f}, {.128f, .092f, .068f}},
    {"hemlock", .013f, .00082f, 900, .95f, 4, 1.0f, .62f, -.14f, .31f, .55f, {.036f, .068f, .022f}, {.112f, .082f, .062f}},
    {"pine", .092f, .00068f, 2000, 0, 5, 0, 1.06f, .30f, .26f, 0, {.052f, .078f, .026f}, {.142f, .092f, .056f}},
};

Habit habit_of(std::string_view name) {
    for (auto& h : habits)
        if (h.name == name) return h;
    return habits[0];
}

struct Sapling {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const Habit habit;
    PartId stem_part = out.register_part("Juvenile stem", "tree.trunk");
    PartId limb_part = out.register_part("Whorled branches", "tree.branch");
    PartId twig_part = out.register_part("Annual shoots", "tree.twig");
    PartId needle_part = out.register_part("Needles", "tree.foliage");
    PartId dead_part = out.register_part("Shaded-out lower twigs", "tree.deadwood");
    MaterialId bark, twig_bark, old_needle, new_needle, brown_needle, dead_wood;
    float height, light, crown, lean, flush;
    bool pine;
    uint32_t sprays[3]{}, tufts = 0, browned = 0; // first prototype of each size class
    static constexpr float spray_length[3] = {.30f, .185f, .105f};

    Sapling(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env), habit(habit_of(params.get_string("species", "douglas_fir"))) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(2.1f, 2.9f) * (.55f + .75f * env.age)), .25f, 6);
        light = saturate(params.get_float("light", .65f));
        lean = std::tan(deg_to_rad(clampf(params.get_float("lean_deg", 0), 0, 35)));
        // Shade slows the leader far more than the side branches, so suppressed saplings turn into low umbrellas.
        crown = height * habit.spread * lerpf(1.42f, 1.f, light) * r.range(.92f, 1.1f);
        crown = std::max(crown, .09f);
        flush = smoothstep(.24f, .34f, env.season) * (1 - smoothstep(.46f, .62f, env.season));
        pine = habit.name == "pine";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        bark = wood_material(lib, B::PonderosaBarkFissure, "Juvenile conifer bark", habit.bark, .27f, .72f, .22f, 95);
        twig_bark = wood_material(lib, B::PonderosaBarkOuter, "Annual shoot bark", lerp(habit.bark, {.125f, .098f, .046f}, .55f), .30f, .7f, .12f, 120);
        dead_wood = wood_material(lib, B::WeatheredTimber, "Shaded-out twig", {.148f, .132f, .112f}, .30f, .92f, .2f, 110);
        auto needle = [&](const char* name, Vec3 rgb, float nir, Vec3 through, float coat) {
            auto m = lib.get(mat_id(B::PonderosaNeedleLive));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.transmittance = Spectrum12::from_rgb_and_nir(through, .58f * nir);
            m.weathering_tint = rgb * Vec3{1.4f, 1.15f, .9f};
            m.coat_weight = coat;
            m.roughness = .62f;
            m.coat_roughness = .45f;
            return lib.register_material(m);
        };
        // Saplings that grew up in shade carry thinner, greener needles than those of the open crown.
        Vec3 green = habit.green * lerpf(1.16f, 1.f, light);
        old_needle = needle("Juvenile needle", green, .46f, green * Vec3{.45f, .62f, .3f}, .09f);
        Vec3 tender = lerp(green * Vec3{1.35f, 1.3f, 1.05f}, {.105f, .172f, .036f}, flush);
        new_needle = needle("Current-year needle", tender, .52f, tender * Vec3{.7f, .8f, .4f}, .07f);
        Vec3 scorched = lerp(Vec3{.185f, .094f, .036f}, {.07f, .045f, .03f}, .6f * env.burn_severity);
        brown_needle = needle("Browned needle", scorched, .34f, {.06f, .028f, .009f}, .04f);
    }

    // Needles along one shoot. Two-ranked shoots part them to the sides, the rest brush forward all round.
    void clothe(CurveSet& set, Rng& r, const Path& shoot, float from, float size, float density, float flat) {
        float len = 0;
        for (size_t i = 1; i < shoot.points.size(); ++i) len += length(shoot.points[i] - shoot.points[i - 1]);
        int count = std::max(6, int(len * (1 - from) * habit.per_metre * density));
        float phase = r.uniform() * kTwoPi;
        for (int i = 0; i < count; ++i) {
            float jitter = r.uniform();
            float t = from + (1 - from) * (i + jitter) / count;
            Vec3 d = shoot.direction(t), p = shoot.at(t);
            Vec3 side = normalize(cross(up, d) + Vec3{1e-4f, 0, 0}), top = cross(d, side);
            float a = phase + i * golden + r.range(-.3f, .3f);
            float across = std::cos(a), above = std::sin(a);
            // The petioles of a pectinate shoot twist until the blades lie in one plane, a few standing above it.
            above = lerpf(above, .28f * std::max(-.25f, above), flat);
            Vec3 outward = normalize(side * across + top * above + side * (across < 0 ? -.35f : .35f) * flat);
            float sweep = r.range(.28f, .62f) + .45f * smoothstep(.82f, 1.f, t);
            Vec3 dir = normalize(outward + d * sweep);
            float l = size * r.range(.76f, 1.1f) * (1 - .3f * smoothstep(.9f, 1.f, t)) * lerpf(.8f, 1, smoothstep(0, .12f, t));
            float w = habit.needle_radius * r.range(.76f, 1.04f);
            float tint = r.range(-.55f, .55f);
            set.add_strand({p, p + dir * (.55f * l), p + dir * l + d * (.10f * l) - up * (.05f * l)}, {w * .8f, w, w * .25f}, tint);
        }
    }

    // A fascicle holds its needles close at the base and lets them splay toward the tips.
    void fascicles(CurveSet& set, Rng& r, const Path& shoot, float from, float len, float density) {
        int count = int(habit.per_metre * density * .27f * length(shoot.points.back() - shoot.points.front()));
        for (int i = 0; i < count; ++i) {
            float jitter = r.uniform();
            float t = from + (1 - from) * (i + jitter) / count;
            Vec3 d = shoot.direction(t), p = shoot.at(t);
            Vec3 side = Basis::from_normal(d).to_world(radial(i * golden + r.range(-.4f, .4f)));
            float open = lerpf(1.12f, .30f, smoothstep(.15f, 1.f, t)) * r.range(.8f, 1.2f);
            Vec3 axis = normalize(d * std::cos(open) + side * std::sin(open));
            float l = len * r.range(.8f, 1.12f), tint = r.range(-.6f, .5f);
            for (int k = 0; k < 3; ++k) {
                Vec3 splay = Basis::from_normal(axis).to_world(radial(k * kTwoPi / 3 + i)) * r.range(.05f, .15f);
                Vec3 tip = p + (axis + splay) * l - up * (l * r.range(.02f, .16f));
                float w = habit.needle_radius;
                set.add_strand({p, p + (axis + splay * .35f) * (.5f * l), tip}, {w * .8f, w, w * .3f}, tint);
            }
        }
    }

    // A twig with its side shoots, built once per size so that needles keep their true length.
    Prototype spray(Seed key, float len, bool alive) {
        Rng r(key);
        Prototype p;
        p.name = alive ? "Needled spray" : "Browned spray";
        auto twig = strands("Shoots", alive ? twig_bark : dead_wood, alive ? twig_part : dead_part);
        auto old = strands("Older needles", alive ? old_needle : brown_needle, alive ? needle_part : dead_part, Type::FlatLinear);
        auto young = strands("Current needles", new_needle, needle_part, Type::FlatLinear);
        float bow = r.range(-.06f, .06f), sag = r.range(.0f, .09f);
        Path axis;
        for (int i = 0; i <= 6; ++i) {
            float t = i / 6.f;
            axis.points.push_back({len * t, len * bow * std::sin(2.6f * t), -len * sag * t * t});
            axis.radii.push_back(lerpf(.0021f, .0008f, t) * (.7f + len));
        }
        twig.add_strand(axis.points, axis.radii);
        float density = alive ? .86f : .32f;
        clothe(old, r, axis, .14f, habit.needle, density, habit.flat);
        int pairs = std::max(2, int(len / (habit.name == "hemlock" ? .022f : .030f)));
        for (int i = 0; i < 2 * pairs; ++i) {
            float jitter = r.range(-.25f, .25f);
            float t = .10f + .80f * (i * .5f + .5f + jitter) / pairs;
            if (t > .93f || r.chance(.18f)) continue;
            float hand = i % 2 ? 1.f : -1.f;
            // Buds set further back have had more seasons to grow.
            float reach = len * (.10f + .44f * std::pow(1 - t, .85f)) * r.range(.75f, 1.15f);
            Vec3 d = axis.direction(t);
            float forward = r.range(.62f, .95f);
            float lift = r.range(-.29f, .32f);
            Vec3 dir = normalize(d * forward + Vec3{-d.y, d.x, 0} * hand + up * lift);
            Path side;
            for (int k = 0; k <= 4; ++k) {
                float u = k / 4.f;
                side.points.push_back(axis.at(t) + dir * (reach * u) + d * (.16f * reach * u * u) - up * (sag * reach * u * u));
                side.radii.push_back(lerpf(.0012f, .0006f, u));
            }
            twig.add_strand(side.points, side.radii);
            clothe(alive && r.chance(.30f + .5f * flush) ? young : old, r, side, .04f, habit.needle * .92f, density, habit.flat);
        }
        for (auto* c : {&twig, &old, &young})
            if (!c->empty()) p.curves.push_back(std::move(*c));
        return p;
    }

    Prototype tuft(Seed key, bool alive) {
        Rng r(key);
        Prototype p;
        p.name = alive ? "Needled candle" : "Browned candle";
        auto twig = strands("Shoot", alive ? twig_bark : dead_wood, alive ? twig_part : dead_part);
        auto needles = strands("Fascicles", alive ? old_needle : brown_needle, alive ? needle_part : dead_part, Type::FlatLinear);
        auto fresh = strands("Current fascicles", new_needle, needle_part, Type::FlatLinear);
        float bow = r.range(-.05f, .05f);
        Path axis;
        for (int i = 0; i <= 5; ++i) {
            float t = i / 5.f;
            axis.points.push_back({.22f * t, .22f * bow * t * t, .02f * t * t});
            axis.radii.push_back(lerpf(.0036f, .0026f, t));
        }
        twig.add_strand(axis.points, axis.radii);
        fascicles(needles, r, axis, .02f, habit.needle, alive ? 1.15f : .5f);
        // The bud at the tip lengthens into a pale candle in spring.
        Vec3 tip = axis.points.back(), d = axis.direction(1);
        float candle = lerpf(.014f, .075f, flush);
        twig.add_strand({tip, tip + d * (.5f * candle), tip + d * candle}, {.0034f, .0036f, .0012f}, .7f);
        if (alive && flush > .1f) {
            Path bud{{tip, tip + d * candle}, {.003f, .001f}};
            fascicles(fresh, r, bud, .1f, .3f * habit.needle, 1.6f);
        }
        for (auto* c : {&twig, &needles, &fresh})
            if (!c->empty()) p.curves.push_back(std::move(*c));
        return p;
    }

    void prototypes() {
        if (pine) {
            for (int i = 0; i < 2 * spray_forms; ++i) {
                uint32_t id = add_group(out, tuft(seed.child("tuft", i), true));
                if (!i) tufts = id;
            }
            browned = add_group(out, tuft(seed.child("tuft", 90), false));
            return;
        }
        for (int s = 0; s < 3; ++s)
            for (int i = 0; i < spray_forms; ++i) {
                uint32_t id = add_group(out, spray(seed.child("spray", s * 16 + i), spray_length[s], true));
                if (!i) sprays[s] = id;
            }
        browned = add_group(out, spray(seed.child("spray", 90), spray_length[1], false));
    }

    InstanceState shade(Rng& r, Vec3 p, float outer) const {
        // Needles inside and low in the crown see less of the sky and stay darker.
        float open = saturate(.30f + .5f * p.z / height + .35f * outer);
        float tone = lerpf(.62f, 1.10f, open) * r.range(.86f, 1.14f), warm = r.range(-.06f, .08f);
        InstanceState s;
        s.instance_id = uint32_t(r.next_u64());
        s.tint_scale = {tone * (1 + warm), tone, tone * (1 - warm)};
        s.nir_scale = lerpf(.88f, 1.04f, open);
        s.scorch = env.burn_severity * r.uniform();
        return s;
    }

    void leaf(Rng& r, Vec3 p, Vec3 dir, float len, float outer, bool dying) {
        float roll = r.range(-.56f, .56f);
        if (pine) {
            float size = clampf(len / .22f, .62f, 1.15f), spin = r.uniform() * kTwoPi;
            uint32_t id = dying ? browned : tufts + uint32_t(r.range_int(0, 2 * spray_forms - 1));
            out.instances[id].add(planar(p, dir, spin, Vec3(size)), shade(r, p, outer));
            return;
        }
        int s = 0;
        while (s < 2 && len < .5f * (spray_length[s] + spray_length[s + 1])) ++s;
        float size = clampf(len / spray_length[s], .55f, 1.3f);
        uint32_t id = dying ? browned : sprays[s] + uint32_t(r.range_int(0, spray_forms - 1));
        if (dying) size = clampf(len / spray_length[1], .5f, 1.2f);
        float hand = r.chance(.5f) ? 1.f : -1.f;
        // Mirrored sprays need their basis kept right-handed, so the face turns instead of flipping.
        Mat4 xf = planar(p, dir, roll + (hand < 0 && habit.flat < .3f ? kPi : 0), Vec3(size));
        out.instances[id].add(xf, shade(r, p, outer));
    }

    void branch(CurveSet& limbs, CurveSet& dead, Seed key, Vec3 foot, float bearing, float len, float rise, float age, bool dying) {
        Rng r(key);
        Vec3 dir = radial(bearing), across = cross(up, dir);
        float bend = r.range(-.21f, .21f), droop = len * (.025f + .26f * age) + .35f * len * env.snow_load;
        float tip = len * r.range(.09f, .24f) * (1 - env.snow_load);
        Path limb;
        constexpr int steps = 7;
        float base = clampf(.0032f + .0062f * len, .002f, .013f);
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            Vec3 p = foot + dir * (len * std::cos(rise) * t) + across * (len * bend * std::sin(2.2f * t))
                   + up * (len * std::sin(rise) * t - droop * std::sin(kPi * .5f * t) * t + tip * t * t * t);
            limb.points.push_back(p);
            limb.radii.push_back(lerpf(base, .0011f, std::pow(t, .8f)));
        }
        (dying ? dead : limbs).add_strand(limb.points, limb.radii, r.range(-.6f, .6f));
        if (dying && r.chance(.45f)) return;

        if (pine) {
            leaf(r, limb.at(.96f), limb.direction(1), .2f, 1, dying);
            // Only the shoots of the last few years still carry needles.
            int clothed = std::max(0, int(std::min(len, .55f) / .13f));
            for (int i = 1; i <= clothed; ++i) {
                float t = 1 - i * .125f / len;
                if (t < .12f) break;
                leaf(r, limb.at(t), limb.direction(t), .2f * (1 - .08f * i), t, dying);
            }
            int nodes = int(len / .24f);
            for (int n = 1; n <= nodes; ++n) {
                float t = 1 - n * .24f / len;
                if (t < .15f) break;
                for (float hand : {-1.f, 1.f}) {
                    if (r.chance(.2f)) continue;
                    float reach = std::min(.62f * n * .15f + .07f, .34f) * r.range(.8f, 1.2f);
                    Vec3 d = limb.direction(t), side = normalize(d * .75f + cross(up, d) * hand + up * r.range(.05f, .4f));
                    Vec3 end = limb.at(t) + side * reach + up * (.12f * reach);
                    limbs.add_strand({limb.at(t), lerp(limb.at(t), end, .5f) - up * (.03f * reach), end}, {.0036f, .003f, .0026f});
                    leaf(r, lerp(limb.at(t), end, .75f), normalize(side + up * .2f), .2f, .8f, dying);
                    if (reach > .2f) leaf(r, lerp(limb.at(t), end, .25f), side, .16f, .6f, dying);
                }
            }
            return;
        }
        float terminal = clampf(.42f * len, .10f, .30f);
        leaf(r, limb.at(1 - .78f * terminal / len), limb.direction(.95f), terminal, 1, dying);
        // Opposed laterals shorten toward the tip and give the bough its flat triangular outline.
        float spacing = lerpf(.115f, .079f, light) * (len < .5f ? .8f : 1.f);
        int pairs = std::max(1, int(len * .88f / spacing));
        for (int i = 0; i < 2 * pairs; ++i) {
            float jitter = r.range(-.3f, .3f);
            float t = .07f + .80f * (i * .5f + .5f + jitter) / pairs;
            if (t > .9f) continue;
            float reach = clampf(len * (.12f + .56f * (1 - t)) * r.range(.75f, 1.15f), .06f, .36f);
            // The oldest shoots against the stem have thinned out.
            if (r.chance(.55f * (1 - smoothstep(0, .28f, t)) * age + .05f)) continue;
            Vec3 d = limb.direction(t), side = cross(up, d) * (i % 2 ? 1.f : -1.f);
            float forward = r.range(.53f, 1.02f);
            float lift = r.range(-.32f, .44f) + .25f * t - .28f * age;
            Vec3 aim = normalize(d * forward + side + up * (lift - .15f * habit.nod));
            leaf(r, limb.at(t), aim, reach, .35f + .65f * t, dying);
        }
    }

    void grow() {
        prototypes();
        Rng r(seed.child("stem"));
        float yearly = lerpf(.115f, .29f, light) * lerpf(.6f, 1.f, smoothstep(.4f, 2.2f, height));
        int years = std::clamp(int(std::round(height / yearly)), 4, 20);
        // Leader growth speeds up as the sapling escapes the ground layer.
        std::vector<float> level(size_t(years) + 1);
        float total = 0;
        for (int k = 1; k <= years; ++k) {
            total += (.55f + .45f * k / years) * r.range(.78f, 1.2f);
            level[size_t(k)] = total;
        }
        for (float& z : level) z *= height / total;

        float girth = clampf(.0062f + .0078f * height, .0065f, .045f) * lerpf(.82f, 1.08f, light);
        float heading = r.uniform() * kTwoPi, wave = r.uniform() * kTwoPi;
        Vec3 wander = radial(heading) * (.037f * height);
        auto axis = [&](float z) {
            float t = z / height;
            // Leaning stems start plumb from a bent foot and stretch toward the light.
            Vec3 p = Vec3{lean * height * std::pow(std::max(0.f, t), 1.35f), 0, z} + wander * (std::sin(5.1f * t + wave) + .8f) * t;
            float bow = smoothstep(.78f, 1.f, t) * smoothstep(.0f, .4f, habit.nod);
            p += radial(heading) * (habit.nod * .11f * height * bow * bow) - up * (habit.nod * .07f * height * bow * bow);
            return p;
        };
        auto radius = [&](float z) { return std::max(.0016f, girth * std::pow(std::max(0.f, 1.02f - z / height), .82f)); };
        TubeGraph stem;
        stem.name = "Juvenile stem";
        float depth = clampf(.10f + .055f * height, .15f, .34f);
        int node = stem.add_node({axis(0) - up * depth, girth * 1.05f, -1, bark, stem_part, 0, 1, .35f});
        node = stem.add_node({axis(0) - up * .02f, girth * 1.22f, node, bark, stem_part, 0, 1, .35f});
        for (int k = 1; k <= 2 * years; ++k) {
            float z = k % 2 ? .5f * (level[size_t(k / 2)] + level[size_t(k / 2 + 1)]) : level[size_t(k / 2)];
            // Each whorl leaves a slight swelling.
            node = stem.add_node({axis(z), radius(z) * (k % 2 ? 1 : 1.08f), node, bark, stem_part});
        }
        TubeMeshOptions o;
        o.radial_segments_base = 14;
        o.radial_segments_min = 5;
        o.subdivisions_per_segment = 2;
        o.bark_ridge_depth = .035f;
        o.bark_ridge_freq = 5;
        o.root_flare_height = 6 * girth;
        auto bole = geom_ops::mesh_tube_graph(stem, o, seed.child("bark"));
        for (size_t i = 0; i < bole.positions.size(); ++i) {
            Vec3 p = bole.positions[i];
            auto& a = bole.attrs[i];
            a.height_above_ground = std::max(0.f, p.z);
            a.color_jitter = clampf(1.4f * gradient_noise(p * Vec3{34, 34, 13}), -1, 1);
            a.ao = .72f + .28f * saturate(p.z / height);
            a.moisture = .4f * env.moisture * (1 - smoothstep(0, .25f, p.z));
        }
        out.meshes.push_back(std::move(bole));

        auto limbs = strands("Whorled branches", twig_bark, limb_part);
        auto dead = strands("Dead lower twigs", dead_wood, dead_part);
        float star = r.uniform() * kTwoPi, open_side = r.uniform() * kTwoPi;
        float pace = lerpf(.34f, .155f, light) * 14 / years; // how soon a branch reaches the crown's edge
        auto add = [&](Seed key, float z, float bearing, float vigor) {
            Rng b(key);
            float below = saturate((height - z) / height);
            float reach = crown * (1 - std::exp(-pace * below * years)) / (1 - std::exp(-pace * years));
            // Snow, deer and shade keep the lowest skirt shorter than the branches above it.
            reach *= vigor * lerpf(.62f, 1, smoothstep(0, .22f, z / height)) * b.range(.62f, 1.2f);
            reach *= 1 - .34f * smoothstep(.1f, .9f, std::cos(bearing - open_side)); // a neighbour shades this flank
            reach = std::max(reach, .055f);
            float shade = smoothstep(.62f, .98f, std::cos(bearing - open_side + .65f * below));
            if (b.chance(.58f * shade * below)) return;
            float rise = lerpf(habit.rise_top, habit.rise_low - .13f, std::pow(below, .74f)) + b.range(-.27f, .24f);
            if (light < .5f) rise *= lerpf(.45f, 1, light * 2);
            float buried = 1 - smoothstep(.02f, .30f, z / height);
            bool dying = b.chance((lerpf(.62f, .16f, light) + .3f * env.weathering * (1 - light)) * buried + .5f * env.burn_severity);
            // Lopsided crowns fill the side where the light comes from, which is where the stem leans.
            if (lean > 0) reach *= 1 + .35f * std::cos(bearing) * saturate(lean * 4);
            branch(limbs, dead, key.child("form"), axis(z), bearing, reach, rise, below, dying);
        };
        for (int k = 1; k < years; ++k) {
            float z = level[size_t(k)];
            if (z < .045f * height) continue;
            int count = std::max(3, habit.whorl + r.range_int(-1, 1));
            float turn = star + k * 1.1f;
            for (int j = 0; j < count; ++j) {
                float off = r.range(-.28f, .28f), lift = r.range(-.012f, .012f) * height;
                if (r.chance(lerpf(.26f, .10f, light))) continue; // browsed or snapped
                add(seed.child("whorl", uint64_t(k * 32 + j)), z + lift * 1.8f, turn + j * kTwoPi / count + off, 1);
            }
            int weak = int(habit.interwhorl * lerpf(1.5f, 3.6f, light) + r.uniform());
            for (int j = 0; j < weak; ++j) {
                float f = (j + r.range(.2f, .8f)) / weak;
                float at = lerpf(z, level[size_t(k) + 1], f), bearing = turn + .6f + j * golden;
                if (k + 1 < years) add(seed.child("between", uint64_t(k * 32 + j)), at, bearing, .55f);
            }
        }
        // Needles clothe the leader itself for the last two or three years.
        Rng l(seed.child("leader"));
        float top = pine ? .2f : .16f, start = level[size_t(std::max(1, years - 3))];
        for (float z = start; z < height - .4f * top; z += .6f * top) leaf(l, axis(z), normalize(axis(z + .04f) - axis(z)), top, 1, false);
        leaf(l, axis(height - .75f * top), normalize(axis(height) - axis(height - .06f)), top, 1, false);

        for (auto* c : {&limbs, &dead})
            if (!c->empty()) out.curves.push_back(std::move(*c));
        forest_hint(out, height, 2 * crown);
        out.estimated_mass_kg = 460 * kPi * girth * girth * height * .55f + .9f * crown * crown * height;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "conifer_sapling_juvenile";
    out.category = "vegetation.tree";
    Sapling(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("conifer_sapling_juvenile", "vegetation.tree",
                    "Juvenile conifer with whorled branches to the ground (Douglas-fir, fir, spruce, hemlock or pine)", generate)
