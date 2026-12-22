#include "../broadleaf_sapling_juvenile/plant_kit.hpp"

namespace {
using namespace sierra;
using namespace sierra::plantkit;

constexpr int spray_forms = 7;

struct Habit {
    std::string_view name;
    SprayStyle spray;
    float height, spread; // metres, and crown radius over height
    int stems;
    float arch;     // how far the stems bow outward
    float spacing;  // between sprays along a branch
    float clear;    // bare share of each stem
    float girth;    // of a stem over its length
    Vec3 green, bark, shoot;
    float coat;     // leathery evergreen leaves shine
    bool evergreen;
    Vec3 berry;
    float berry_size; // radius in metres, 0 for none
};
const Habit habits[] = {
    {"salal", {.leaf = {Outline::Ovate, .62f, .38f, .04f, .16f, .12f}, .length = .21f, .leaf_length = .080f, .nodes = 7, .petiole = .06f,
               .droop = .10f, .zigzag = .05f, .girth = .0019f},
     1.15f, .74f, 20, .55f, .085f, .18f, .0062f, {.036f, .072f, .020f}, {.135f, .082f, .055f}, {.170f, .070f, .042f}, .20f, true,
     {.030f, .020f, .045f}, .0042f},
    {"huckleberry", {.leaf = {Outline::Ovate, .50f, .5f, .05f, .10f, .05f}, .length = .20f, .leaf_length = .026f, .nodes = 13, .petiole = .05f,
                     .droop = .06f, .zigzag = .028f, .girth = .0012f},
     1.6f, .56f, 15, .34f, .045f, .20f, .0056f, {.050f, .100f, .026f}, {.112f, .100f, .066f}, {.080f, .112f, .034f}, .05f, false,
     {.36f, .030f, .018f}, .0040f},
    {"rhododendron", {.leaf = {Outline::Ovate, .29f, .55f, 0, .12f, .16f}, .length = .17f, .leaf_length = .135f, .nodes = 9, .petiole = .10f,
                      .whorled = .92f, .droop = .34f, .zigzag = .015f, .girth = .0032f},
     2.0f, .62f, 14, .42f, .068f, .30f, .0084f, {.034f, .064f, .022f}, {.160f, .112f, .082f}, {.110f, .105f, .055f}, .16f, true, {}, 0},
    {"hazel", {.leaf = {Outline::Ovate, .78f, .5f, .12f, .12f, .12f}, .length = .30f, .leaf_length = .088f, .nodes = 7, .petiole = .10f,
               .droop = .16f, .zigzag = .030f, .girth = .0017f},
     2.3f, .60f, 14, .48f, .100f, .20f, .0056f, {.048f, .098f, .024f}, {.158f, .124f, .092f}, {.130f, .088f, .056f}, .03f, false, {}, 0},
    {"elderberry", {.leaf = {Outline::Ovate, .36f, .4f, .09f, .14f, .18f}, .length = .30f, .leaf_length = .125f, .nodes = 3, .opposite = true,
                    .leaflets = 7, .petiole = .30f, .droop = .28f, .zigzag = 0, .girth = .0034f},
     2.3f, .62f, 11, .52f, .105f, .20f, .0076f, {.044f, .090f, .022f}, {.170f, .142f, .108f}, {.112f, .118f, .052f}, .04f, false,
     {.40f, .032f, .016f}, .0036f},
};

Habit habit_of(std::string_view name) {
    for (auto& h : habits)
        if (h.name == name) return h;
    return habits[0];
}

struct Shrub {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const Habit habit;
    PartId stem_part = out.register_part("Basal stems", "shrub.stem");
    PartId twig_part = out.register_part("Leafy shoots", "shrub.twig");
    PartId leaf_part = out.register_part("Shade leaves", "shrub.foliage");
    PartId fruit_part = out.register_part("Flowers and berries", "shrub.fruit");
    MaterialId bark, shoot, dead, berry, petal;
    std::array<MaterialId, 4> greens;
    float height, light, crown;
    uint32_t first = 0, fruit = 0;
    float ripe = 0, bloom = 0;
    CurveSet canes, twigs, snags;

    Shrub(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env), habit(habit_of(params.get_string("species", "salal"))) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", habit.height * r.range(.88f, 1.12f) * (.6f + .6f * env.age)), .25f, 4);
        light = saturate(params.get_float("light", .45f));
        crown = .5f * clampf(params.get_float("width", 2 * height * habit.spread * r.range(.9f, 1.12f)), .2f, 5);
        auto& lib = out.custom_materials;
        bark = wood_material(lib, B::PonderosaBarkOuter, "Shrub bark", habit.bark, .32f, .78f, .14f, 85);
        shoot = wood_material(lib, B::PonderosaBarkOuter, "Shrub shoot", habit.shoot, .36f, .6f, .05f, 140);
        dead = wood_material(lib, B::WeatheredTimber, "Dead cane", {.205f, .185f, .160f}, .33f, .92f, .2f, 110);
        float turn = habit.evergreen ? 0 : turned(env.season);
        for (int i = 0; i < int(greens.size()); ++i) {
            float tone = .82f + .12f * i, own = saturate(turn * (1.25f - .15f * i));
            Vec3 green = habit.green * Vec3{tone * (.92f + .08f * i), tone, tone};
            Vec3 fall = lerp(Vec3{.42f, .30f, .045f}, Vec3{.40f, .125f, .030f}, habit.name == "huckleberry" ? .9f : i / 4.f);
            Vec3 c = lerp(green, fall, own), through = lerp(green * Vec3{.8f, 1.15f, .4f}, fall * .7f, own);
            greens[size_t(i)] = leaf_material(lib, "Shrub leaf " + std::to_string(i), c, .47f, through * (habit.evergreen ? .55f : 1.f),
                                              habit.coat, habit.evergreen ? .40f : .54f);
        }
        berry = wood_material(lib, B::LimeMortar, "Berry skin", habit.berry, .42f, .32f, 0, 40);
        petal = leaf_material(lib, "Rhododendron corolla", {.60f, .24f, .40f}, .62f, {.34f, .12f, .22f}, .02f, .6f);
        ripe = habit.berry_size > 0 ? smoothstep(.44f, .52f, env.season) * (1 - smoothstep(.70f, .82f, env.season)) : 0;
        bloom = habit.name == "rhododendron" ? smoothstep(.29f, .34f, env.season) * (1 - smoothstep(.42f, .48f, env.season)) : 0;
        canes = strands("Basal stems", bark, stem_part);
        twigs = strands("Lateral shoots", shoot, twig_part);
        snags = strands("Dead canes", dead, stem_part);
    }

    void prototypes() {
        SprayStyle s = habit.spray;
        s.cover = .96f * (habit.evergreen ? 1 : leaf_out(env.season)) * (1 - .97f * env.burn_severity);
        for (int i = 0; i < spray_forms; ++i) {
            uint32_t id = add_group(out, leaf_spray(seed.child("spray", i), s, shoot, greens, twig_part, leaf_part, "Shrub spray"));
            if (!i) first = id;
        }
        if (ripe <= 0 && bloom <= 0) return;
        Prototype p;
        p.name = bloom > 0 ? "Flower truss" : "Berry cluster";
        Rng r(seed.child("fruit"));
        if (bloom > 0) {
            Mesh m;
            m.default_material = petal;
            m.default_part = fruit_part;
            m.double_sided = true;
            for (int i = 0; i < 13; ++i) {
                Vec3 out_dir = normalize(radial(i * golden) * (.35f + .06f * i) + up * (1.1f - .07f * i));
                Vec3 mouth = out_dir * .045f;
                Basis b = Basis::from_normal(out_dir);
                for (int k = 0; k < 5; ++k) {
                    Vec3 aim = normalize(out_dir * .75f + b.to_world(radial(k * kTwoPi / 5 + i)));
                    add_leaf(m, r, {Outline::Ovate, .72f, .55f, .04f, .1f, .3f}, mouth, aim, out_dir, .034f, petal, r.range(-.5f, .5f));
                }
            }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
        } else {
            auto stalks = strands("Fruit stalks", shoot, fruit_part);
            bool panicle = habit.name == "elderberry";
            int count = panicle ? 70 : habit.name == "salal" ? 7 : 3;
            for (int i = 0; i < count; ++i) {
                float f = (i + .5f) / count;
                Vec3 d = panicle ? normalize(radial(i * golden) * (1.05f - .7f * f) + up * (.3f + f)) : normalize(radial(i * golden) * .5f - up);
                Vec3 heart = panicle ? up * (.055f * f) : Vec3{.022f * i, 0, -.004f * i};
                Vec3 q = heart + d * (panicle ? .034f * (1.1f - .5f * f) : .012f);
                float size = habit.berry_size * r.range(.8f, 1.15f);
                stalks.add_strand({heart, lerp(heart, q, .5f), q}, {.0007f, .0006f, .0006f});
                auto m = geom_ops::make_displaced_rock(Seed(7), Vec3(size), {.subdivisions = 1, .fracture_planes = 0, .fracture_strength = 0,
                    .ridge_strength = 0, .micro_roughness = 0, .flatten_bottom = 0, .material = berry, .part = fruit_part});
                Mesh one;
                one.default_material = berry;
                one.default_part = fruit_part;
                geom_ops::append_mesh(one, m, Mat4::translation(q + d * size), r.range(-.6f, .6f));
                p.meshes.empty() ? p.meshes.push_back(std::move(one)) : geom_ops::append_mesh(p.meshes[0], one);
            }
            p.curves.push_back(std::move(stalks));
        }
        fruit = add_group(out, std::move(p));
    }

    void spray(Rng& r, Vec3 p, Vec3 dir, float size) {
        float roll = r.range(-.3f, .3f);
        float edge = length(Vec2{p.x, p.y}) / crown, open = .12f + .62f * p.z / height + .25f * edge + r.range(0.f, .15f);
        dir.z *= habit.spray.whorled > .5f ? 1.f : .5f;
        if (dir.z < 0 && p.z < .12f) dir.z = .1f;
        out.instances[first + uint32_t(r.range_int(0, spray_forms - 1))].add(planar(p, dir, roll, Vec3(size)), leaf_light(r, open));
        bool showy = r.chance(bloom > 0 ? .5f * bloom * open : .26f * ripe * open);
        if (!fruit || !showy) return;
        Vec3 at = p + normalize(dir) * ((bloom > 0 ? 1.f : .4f) * habit.spray.length * size);
        out.instances[fruit].add(Mat4::translation(at) * Mat4::rotation_z(r.uniform() * kTwoPi), leaf_light(r, .9f));
    }

    void cane(int index) {
        Seed key = seed.child("cane", index);
        Rng r(key);
        int count = habit.stems;
        // The oldest stems stand in the middle and younger suckers rise around them.
        float rank = (index + .5f) / count, bearing = index * golden + r.range(-.4f, .4f);
        Vec3 dir = radial(bearing), across = cross(up, dir);
        float tall = height * lerpf(1.02f, .52f, rank * r.range(.6f, 1.15f)) * r.range(.88f, 1.06f);
        float out_reach = crown * lerpf(.18f, .92f, std::sqrt(rank)) * r.range(.8f, 1.1f);
        Vec3 foot = dir * (crown * .17f * std::sqrt(rank)) * r.range(.6f, 1.3f);
        float wave = r.uniform() * kTwoPi, crook = r.range(.015f, .05f) * tall, bend = r.range(-.25f, .25f) * out_reach;
        float girth = clampf(habit.girth * tall * r.range(.8f, 1.25f), .0025f, .024f);
        bool lost = r.chance(.06f + .12f * env.weathering + .6f * env.burn_severity);
        Path stem;
        constexpr int steps = 11;
        for (int i = -1; i <= steps; ++i) {
            float t = std::max(0, i) / float(steps);
            Vec3 p = foot + dir * (out_reach * std::pow(t, lerpf(1.1f, 1.9f, habit.arch))) + across * (bend * t * t);
            p += (across * std::sin(8 * t + wave) + dir * std::sin(6.1f * t + 2 * wave)) * (crook * t);
            // Arching species reach their height before the tip and nod beyond it.
            p.z = tall * (t * (1 + .55f * habit.arch) - .55f * habit.arch * t * t * t) - .25f * env.snow_load * tall * t * t;
            if (i < 0) p = foot - up * (.15f + .05f * height) - dir * .02f;
            stem.points.push_back(p);
            stem.radii.push_back(lerpf(girth, .0016f, std::pow(t, .85f)));
        }
        (lost ? snags : canes).add_strand(stem.points, stem.radii, r.range(-.7f, .7f));
        auto up_stem = [&](float t) { return (1 + t * steps) / float(steps + 1); }; // skips the buried node
        if (lost) return;
        float bare = habit.clear * lerpf(1.35f, .8f, light);
        int laterals = std::max(2, int((1 - bare) * (tall + .5f * out_reach) / (1.55f * habit.spacing)));
        for (int i = 0; i < laterals; ++i) {
            Rng b(key.child("lateral", i));
            float jitter = b.uniform();
            float t = up_stem(bare + (1 - bare) * (i + jitter) / laterals);
            Vec3 d = stem.direction(t), from = stem.at(t);
            Vec3 side = Basis::from_normal(d).to_world(radial(i * golden + bearing));
            Vec3 aim = normalize(side + d * b.range(.4f, .9f) + dir * .25f);
            aim.z = lerpf(aim.z, .12f, .55f);
            float reach = crown * b.range(.16f, .42f) * (1.1f - .55f * t);
            Vec3 tip = from + aim * reach, mid = lerp(from, tip, .5f) + up * (.06f * reach);
            twigs.add_strand({from, mid, tip}, {std::min(.0045f, .6f * stem.radius(t)), .002f, .0014f}, b.range(-.6f, .6f));
            spray(b, tip, aim, b.range(.82f, 1.12f));
            int more = int(reach / habit.spacing);
            for (int k = 0; k < more; ++k) {
                float f = (k + b.uniform()) / more;
                Vec3 at = f < .5f ? lerp(from, mid, 2 * f) : lerp(mid, tip, 2 * f - 1);
                Vec3 fan = normalize(aim + cross(up, aim) * ((k % 2 ? 1.f : -1.f) * b.range(.6f, 1.3f)));
                spray(b, at, fan, b.range(.7f, 1.0f));
            }
        }
        spray(r, stem.points.back(), stem.direction(1), r.range(.85f, 1.1f));
        spray(r, stem.at(.93f), normalize(stem.direction(.95f) + across * .7f), r.range(.8f, 1.f));
    }

    void grow() {
        prototypes();
        for (int i = 0; i < habit.stems; ++i) cane(i);
        for (auto* c : {&canes, &twigs, &snags})
            if (!c->empty()) out.curves.push_back(std::move(*c));
        forest_hint(out, height, 2 * crown);
        out.estimated_mass_kg = 2.2f * crown * crown * height;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "woodland_understory_shrub";
    out.category = "vegetation.shrub";
    Shrub(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("woodland_understory_shrub", "vegetation.shrub",
                    "Shade-tolerant forest shrub (salal, huckleberry, rhododendron, hazel or elderberry)", generate)
