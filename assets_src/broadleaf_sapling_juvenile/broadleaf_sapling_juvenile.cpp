#include "plant_kit.hpp"

namespace {
using namespace sierra;
using namespace sierra::plantkit;

constexpr int spray_forms = 6;

struct Habit {
    std::string_view name;
    SprayStyle spray;
    float rise;    // elevation of the branches in radians
    float spread;  // crown radius over height
    float crooked; // wander of the stem
    Vec3 green, autumn, bark, shoot;
    float marcescent; // share of the dead leaves that hang on through the winter
};
const Habit habits[] = {
    {"maple", {.leaf = {Outline::Maple, .96f, .4f, 0, .16f, .16f}, .length = .30f, .leaf_length = .102f, .nodes = 4, .opposite = true,
               .petiole = .62f, .droop = .26f, .zigzag = 0},
     .80f, .25f, .010f, {.046f, .094f, .021f}, {.46f, .112f, .022f}, {.150f, .152f, .118f}, {.150f, .066f, .040f}, 0},
    {"oak", {.leaf = {Outline::Oak, .60f, .6f, 0, .20f, .14f}, .length = .25f, .leaf_length = .128f, .nodes = 5, .petiole = .10f,
             .whorled = .45f, .droop = .20f, .zigzag = .014f},
     .74f, .24f, .020f, {.043f, .080f, .021f}, {.255f, .092f, .030f}, {.162f, .150f, .126f}, {.118f, .092f, .058f}, .35f},
    {"beech", {.leaf = {Outline::Ovate, .52f, .45f, .05f, .10f, .10f}, .length = .38f, .leaf_length = .082f, .nodes = 9, .petiole = .06f,
               .droop = .12f, .zigzag = .020f},
     .42f, .31f, .014f, {.049f, .100f, .022f}, {.42f, .215f, .052f}, {.232f, .230f, .212f}, {.122f, .090f, .062f}, .7f},
    {"birch", {.leaf = {Outline::Ovate, .66f, .34f, .11f, .14f, .16f}, .length = .32f, .leaf_length = .064f, .nodes = 8, .petiole = .28f,
               .droop = .42f, .zigzag = .012f},
     .92f, .22f, .012f, {.050f, .098f, .024f}, {.50f, .33f, .040f}, {.196f, .118f, .078f}, {.108f, .062f, .042f}, 0},
};

Habit habit_of(std::string_view name) {
    for (auto& h : habits)
        if (h.name == name) return h;
    return habits[0];
}

struct Whip {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const Habit habit;
    PartId stem_part = out.register_part("Sapling stem", "tree.trunk");
    PartId limb_part = out.register_part("Branches", "tree.branch");
    PartId twig_part = out.register_part("Leafy shoots", "tree.twig");
    PartId leaf_part = out.register_part("Shade leaves", "tree.foliage");
    MaterialId bark, young_bark;
    std::array<MaterialId, 4> greens;
    float height, light, crown, lean;
    int stems;
    uint32_t first = 0;
    CurveSet limbs;

    Whip(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env), habit(habit_of(params.get_string("species", "maple"))) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(2.7f, 3.6f) * (.55f + .75f * env.age)), .3f, 7);
        light = saturate(params.get_float("light", .5f));
        lean = std::tan(deg_to_rad(clampf(params.get_float("lean_deg", 0), 0, 40)));
        stems = int(clampf(params.get_float("stems", 1), 1, 5));
        crown = std::max(.12f, height * habit.spread * lerpf(1.2f, 1.f, light) * r.range(.9f, 1.15f));
        materials();
        limbs = strands("Branches", young_bark, limb_part);
    }

    void materials() {
        auto& lib = out.custom_materials;
        bark = wood_material(lib, B::PonderosaBarkOuter, "Smooth juvenile bark", habit.bark, .34f, .68f, .10f, 70);
        young_bark = wood_material(lib, B::PonderosaBarkOuter, "Young shoot bark", habit.shoot, .32f, .6f, .06f, 130);
        float turn = turned(env.season), dry = smoothstep(.86f, .97f, env.season) + (1 - smoothstep(.08f, .2f, env.season));
        for (int i = 0; i < int(greens.size()); ++i) {
            float tone = .84f + .11f * i, own = saturate(turn * (1.25f - .16f * i));
            Vec3 green = habit.green * Vec3{tone * (.92f + .07f * i), tone, tone};
            Vec3 fall = lerp(habit.autumn, habit.autumn * Vec3{.95f, 1.75f, 1.2f}, i / 3.f);
            Vec3 c = lerp(lerp(green, fall, own), {.215f, .118f, .058f}, saturate(dry));
            Vec3 through = lerp(green * Vec3{.95f, 1.25f, .42f}, fall * .72f, own) * (1 - .55f * saturate(dry));
            greens[size_t(i)] = leaf_material(lib, "Sapling leaf " + std::to_string(i), c, .48f, through, .06f, .52f);
        }
    }

    void sprays() {
        SprayStyle s = habit.spray;
        float hang = std::max(leaf_out(env.season), habit.marcescent);
        s.cover = .95f * hang * (1 - .95f * env.burn_severity) * (1 - .25f * env.wind_damage);
        s.length *= lerpf(.55f, 1.f, smoothstep(.3f, 1.6f, height));
        for (int i = 0; i < spray_forms; ++i) {
            auto p = leaf_spray(seed.child("spray", i), s, young_bark, greens, twig_part, leaf_part, "Shade spray");
            uint32_t id = add_group(out, std::move(p));
            if (!i) first = id;
        }
    }

    void spray(Rng& r, Vec3 p, Vec3 dir, float size) {
        float roll = r.range(-.25f, .25f), open = .25f + .55f * p.z / height + r.range(0.f, .3f);
        // Shoots level out so that their leaves do not shade one another.
        dir.z *= .45f;
        uint32_t id = first + uint32_t(r.range_int(0, spray_forms - 1));
        out.instances[id].add(planar(p, dir, roll, Vec3(size)), leaf_light(r, open));
    }

    void branch(Seed key, Vec3 foot, float bearing, float len, float rise, float girth) {
        Rng r(key);
        Vec3 dir = radial(bearing), across = cross(up, dir);
        float bend = r.range(-.18f, .18f), wave = r.uniform() * kTwoPi;
        Path limb;
        constexpr int steps = 7;
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            // Steep where it leaves the stem, then arching toward the horizontal.
            float climb = std::sin(rise) * (t - .42f * t * t) - (.10f + .5f * env.snow_load) * t * t * t;
            limb.points.push_back(foot + dir * (len * std::cos(rise * (1 - .4f * t)) * t) + up * (len * climb)
                                  + across * (len * (bend * t * t + .018f * std::sin(9 * t + wave))));
            limb.radii.push_back(lerpf(girth, .0012f, std::pow(t, .75f)));
        }
        limbs.add_strand(limb.points, limb.radii, r.range(-.6f, .6f));
        spray(r, limb.at(.93f), limb.direction(1), r.range(.85f, 1.1f));
        int count = int(len / lerpf(.092f, .068f, light));
        float hand = r.chance(.5f) ? 1.f : -1.f;
        for (int i = 0; i < count; ++i) {
            float t = .24f + .68f * (i + r.uniform()) / count;
            Vec3 d = limb.direction(t), side = normalize(cross(up, d)) * (i % 2 ? hand : -hand);
            Vec3 aim = normalize(d * r.range(.5f, .9f) + side + up * r.range(-.05f, .3f));
            float reach = len * (1 - t) * r.range(.3f, .62f);
            Vec3 tip = limb.at(t) + aim * reach;
            if (reach > .07f)
                limbs.add_strand({limb.at(t), lerp(limb.at(t), tip, .5f) + up * (.05f * reach), tip}, {limb.radius(t) * .6f, .0018f, .0013f});
            else tip = limb.at(t);
            spray(r, tip, aim, r.range(.72f, 1.05f));
            if (reach > .22f) spray(r, lerp(limb.at(t), tip, .45f), normalize(d + side * -.4f), r.range(.7f, .95f));
        }
    }

    void stem(TubeGraph& graph, int index) {
        Seed key = seed.child("stem", index);
        Rng r(key);
        float share = index ? r.range(.55f, .9f) : 1, tall = height * share;
        float bearing = index * golden + r.uniform() * .8f;
        Vec3 foot = index ? radial(bearing) * r.range(.05f, .13f) : Vec3{};
        Vec3 aside = index ? radial(bearing) * r.range(.12f, .26f) : Vec3{};
        float girth = clampf(.0046f + .0066f * tall, .005f, .04f) * lerpf(.86f, 1.1f, light);
        float wave = r.uniform() * kTwoPi, turn = r.uniform() * kTwoPi;
        Vec3 wander = radial(turn) * (habit.crooked * tall), cross_wander = radial(turn + 1.9f) * (.6f * habit.crooked * tall);
        auto axis = [&](float t) {
            float over = lean * tall * std::pow(std::max(0.f, t), 1.5f);
            return foot + aside * (tall * t * t) + Vec3{over, 0, tall * t} + wander * std::sin(6.3f * t + wave) * t
                 + cross_wander * std::sin(11 * t + turn) * t;
        };
        auto radius = [&](float t) { return std::max(.0015f, girth * std::pow(std::max(0.f, 1.02f - t), .8f)); };
        float depth = clampf(.12f + .035f * tall, .15f, .32f);
        int node = graph.add_node({axis(0) - up * depth, girth * 1.05f, -1, bark, stem_part, 0, 1, .3f});
        constexpr int steps = 16;
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            node = graph.add_node({axis(t), radius(t) * (i ? 1 : 1.2f), node, bark, stem_part, 0, 1, i < 2 ? .3f : 0});
        }
        // A whip forks once it has lost its leader to frost, browsing or a falling limb.
        bool forked = r.chance(.45f) && tall > 1.2f;
        float fork = r.range(.5f, .72f), way = r.uniform() * kTwoPi;
        float clear = lerpf(.34f, .16f, light) * smoothstep(.4f, 1.8f, tall);
        int count = std::max(3, int(std::round(lerpf(7.2f, 9.6f, light) * std::sqrt(tall) * r.range(.9f, 1.25f))));
        for (int i = 0; i < count; ++i) {
            float jitter = r.uniform();
            float t = clear + (.96f - clear) * (i + jitter) / count;
            float around = habit.spray.opposite ? (i / 2) * 1.57f + (i % 2) * kPi : i * golden;
            around += turn + r.range(-.4f, .4f);
            float dome = std::sqrt(std::max(.05f, 1 - std::pow((t - .55f) / .52f, 2.f)));
            float len = crown * share * dome * r.range(.62f, 1.18f);
            if (lean > 0) len *= 1 + .4f * std::cos(around) * saturate(3 * lean);
            float rise = lerpf(habit.rise, std::min(1.25f, habit.rise + .5f), t) + r.range(-.15f, .15f);
            if (light < .5f) rise *= lerpf(.6f, 1.f, 2 * light);
            branch(key.child("branch", i), axis(t), around, std::max(.10f, len), rise, std::min(.62f * radius(t), .011f));
        }
        if (forked) branch(key.child("fork"), axis(fork), way, tall * r.range(.3f, .42f), 1.12f, .8f * radius(fork));
        Rng tip(key.child("tip"));
        for (int i = 0; i < 3; ++i) spray(tip, axis(.99f - .05f * i), normalize(radial(turn + i * golden) + up * .8f), tip.range(.8f, 1.05f));
    }

    void grow() {
        sprays();
        TubeGraph graph;
        graph.name = "Sapling stems";
        for (int i = 0; i < stems; ++i) stem(graph, i);
        TubeMeshOptions o;
        o.radial_segments_base = 14;
        o.radial_segments_min = 5;
        o.subdivisions_per_segment = 2;
        o.bark_ridge_depth = .02f;
        o.bark_ridge_freq = 5;
        o.root_flare_height = .12f;
        auto bole = geom_ops::mesh_tube_graph(graph, o, seed.child("bark"));
        bool birch = habit.name == "birch";
        for (size_t i = 0; i < bole.positions.size(); ++i) {
            Vec3 p = bole.positions[i];
            auto& a = bole.attrs[i];
            a.height_above_ground = std::max(0.f, p.z);
            // Lenticels ring the stem, longest on birch.
            float ring = gradient_noise(p * Vec3{birch ? 18.f : 45.f, birch ? 18.f : 45.f, 95});
            a.color_jitter = clampf(.9f * gradient_noise(p * Vec3{9, 9, 5}) + (birch ? 1.5f : .7f) * smoothstep(.15f, .5f, ring), -1, 1);
            a.moisture = .35f * env.moisture * (1 - smoothstep(0, .3f, p.z));
        }
        out.meshes.push_back(std::move(bole));
        out.curves.push_back(std::move(limbs));
        forest_hint(out, height, 2 * crown);
        float girth = .0046f + .0066f * height;
        out.estimated_mass_kg = stems * 560 * kPi * girth * girth * height * .5f + .5f * crown * crown;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "broadleaf_sapling_juvenile";
    out.category = "vegetation.tree";
    Whip(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("broadleaf_sapling_juvenile", "vegetation.tree",
                    "Slender understory sapling with airy shade leaves (maple, oak, beech or birch)", generate)
