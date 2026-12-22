#include "../broadleaf_sapling_juvenile/plant_kit.hpp"

namespace {
using namespace sierra;
using namespace sierra::plantkit;

constexpr int spray_forms = 7;

// A clump of leaning stems on a stream bank. Local +X points out over the water and Y runs along the bank.
struct Thicket {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    bool willow;
    PartId stem_part = out.register_part("Leaning stems", "tree.trunk");
    PartId limb_part = out.register_part("Branches", "tree.branch");
    PartId twig_part = out.register_part("Leafy shoots", "tree.twig");
    PartId leaf_part = out.register_part("Leaves", "tree.foliage");
    PartId cone_part = out.register_part("Woody cones and catkins", "tree.cone");
    MaterialId bark, shoot, dead, cone;
    std::array<MaterialId, 4> greens;
    float height, half_length, overhang, light;
    int stems;
    uint32_t first = 0, cones = 0;
    CurveSet limbs, snags;

    Thicket(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env), willow(params.get_string("species", "alder") == "willow") {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(4.2f, 5.2f) * (.62f + .55f * env.age)), 1, 8);
        half_length = .5f * clampf(params.get_float("length", .72f * height * r.range(.85f, 1.15f)), .5f, 9);
        overhang = saturate(params.get_float("overhang", .55f));
        light = saturate(params.get_float("light", .7f));
        stems = int(clampf(params.get_float("stems", 8 + 4.0f * half_length), 3, 26));
        auto& lib = out.custom_materials;
        bark = wood_material(lib, B::PonderosaBarkOuter, willow ? "Willow bark" : "Alder bark",
                             willow ? Vec3{.150f, .128f, .090f} : Vec3{.205f, .200f, .180f}, .33f, .74f, .12f, 60);
        shoot = wood_material(lib, B::PonderosaBarkOuter, "Bank shoot", willow ? Vec3{.180f, .125f, .040f} : Vec3{.108f, .074f, .052f}, .34f, .6f, .05f, 140);
        dead = wood_material(lib, B::WeatheredTimber, "Dead bank stem", {.190f, .172f, .148f}, .33f, .92f, .22f, 100);
        cone = wood_material(lib, B::PineCone, "Alder cone", {.070f, .044f, .030f}, .20f, .85f, .3f, 160);
        float turn = turned(env.season) * (willow ? 1.f : .45f); // alder sheds its leaves half green
        Vec3 base = willow ? Vec3{.062f, .100f, .036f} : Vec3{.040f, .084f, .021f};
        for (int i = 0; i < int(greens.size()); ++i) {
            float tone = .83f + .115f * i;
            Vec3 green = base * Vec3{tone * (.92f + .07f * i), tone, tone}, fall{.40f, .29f, .040f};
            Vec3 c = lerp(green, fall, turn), through = lerp(green * Vec3{.9f, 1.2f, .4f}, fall * .7f, turn);
            greens[size_t(i)] = leaf_material(lib, "Bank leaf " + std::to_string(i), c, .48f, through, .08f, .5f);
        }
        limbs = strands("Branches", shoot, limb_part);
        snags = strands("Dead branches", dead, limb_part);
    }

    void prototypes() {
        SprayStyle s = willow
            ? SprayStyle{.leaf = {Outline::Ovate, .17f, .42f, .03f, .1f, .16f}, .length = .40f, .leaf_length = .100f, .nodes = 15, .petiole = .06f,
                         .droop = .34f, .zigzag = .006f, .girth = .0018f}
            : SprayStyle{.leaf = {Outline::Ovate, .66f, .42f, .10f, .12f, .10f}, .length = .34f, .leaf_length = .094f, .nodes = 8, .petiole = .16f,
                         .droop = .22f, .zigzag = .022f, .girth = .0020f};
        s.cover = .96f * leaf_out(env.season) * (1 - .97f * env.burn_severity);
        for (int i = 0; i < spray_forms; ++i) {
            uint32_t id = add_group(out, leaf_spray(seed.child("spray", i), s, shoot, greens, twig_part, leaf_part, "Bank spray"));
            if (!i) first = id;
        }
        if (willow) return;
        // Last year's cones stay on alder all year, with next spring's catkins beside them.
        Prototype p;
        p.name = "Alder cones";
        auto stalk = strands("Cone stalks", shoot, cone_part);
        auto scales = strands("Cones and catkins", cone, cone_part);
        for (int i = 0; i < 4; ++i) {
            Vec3 d = normalize(radial(i * golden) * .9f - up * .5f), foot = d * .022f, tip = foot + d * .019f;
            stalk.add_strand({{}, foot * .5f, foot}, {.0010f, .0008f, .0008f});
            scales.add_strand({foot, lerp(foot, tip, .35f), lerp(foot, tip, .7f), tip}, {.0035f, .0068f, .0062f, .0025f}, .3f * i - .4f);
        }
        for (int i = 0; i < 3; ++i) {
            Vec3 foot{.02f + .008f * i, .006f * i, 0};
            scales.add_strand({foot, foot - up * .018f, foot - up * .036f + Vec3{.003f, 0, 0}}, {.0022f, .0030f, .0018f}, .8f);
        }
        p.curves.push_back(std::move(stalk));
        p.curves.push_back(std::move(scales));
        cones = add_group(out, std::move(p));
    }

    void spray(Rng& r, Vec3 p, Vec3 dir, float size) {
        float roll = r.range(-.35f, .35f), open = .15f + .65f * p.z / height + .06f * p.x + r.range(0.f, .2f);
        dir.z *= willow ? .9f : .55f;
        out.instances[first + uint32_t(r.range_int(0, spray_forms - 1))].add(planar(p, dir, roll, Vec3(size)), leaf_light(r, open));
        if (cones && r.chance(.22f)) out.instances[cones].add(Mat4::translation(p) * Mat4::rotation_z(r.uniform() * kTwoPi), {});
    }

    void branch(Seed key, Vec3 foot, Vec3 dir, float len, float girth) {
        Rng r(key);
        float bend = r.range(-.16f, .16f), sag = (willow ? .30f : .16f) + .4f * env.snow_load;
        Vec3 across = normalize(cross(up, dir));
        Path limb;
        constexpr int steps = 6;
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            limb.points.push_back(foot + dir * (len * t) + across * (len * bend * t * t) + up * (len * (.16f * t - sag * t * t)));
            limb.radii.push_back(lerpf(girth, .0014f, std::pow(t, .8f)));
        }
        limbs.add_strand(limb.points, limb.radii, r.range(-.6f, .6f));
        spray(r, limb.at(.95f), limb.direction(1), r.range(.85f, 1.12f));
        int count = int(len / (willow ? .058f : .060f));
        for (int i = 0; i < count; ++i) {
            float t = .16f + .78f * (i + r.uniform()) / count;
            Vec3 d = limb.direction(t), side = normalize(cross(up, d)) * (i % 2 ? 1.f : -1.f);
            Vec3 aim = normalize(d * r.range(.5f, 1.f) + side * r.range(.6f, 1.1f) + up * r.range(-.15f, .25f));
            float reach = len * (1 - t) * r.range(.25f, .55f);
            Vec3 tip = limb.at(t);
            if (reach > .08f) {
                tip += aim * reach;
                limbs.add_strand({limb.at(t), lerp(limb.at(t), tip, .5f) + up * (.05f * reach), tip}, {.55f * limb.radius(t), .002f, .0014f});
            }
            spray(r, tip, aim, r.range(.72f, 1.08f));
        }
    }

    void stem(TubeGraph& graph, int index) {
        Seed key = seed.child("stem", index);
        Rng r(key);
        // Stems share a few root crowns strung along the bank.
        int crowns = std::max(1, int(std::round(half_length * 1.5f))), home = index % crowns;
        float along = crowns > 1 ? lerpf(-.78f, .78f, float(home) / float(crowns - 1)) * half_length : 0;
        along += Rng(seed.child("crown", home)).range(-.2f, .2f) * half_length;
        Vec2 d = r.disk();
        Vec3 foot{.16f * d.x - .06f * height * overhang, along + .20f * d.y, 0};
        float tall = height * (index < crowns ? r.range(.88f, 1.02f) : r.range(.42f, .92f));
        bool lost = index >= crowns && r.chance(.10f + .5f * env.burn_severity);
        // Most lean toward the open water, some up the bank, and all spread away from one another.
        float toward = overhang * r.range(.25f, .95f) - (r.chance(.22f) ? .35f : 0);
        Vec3 lean = Vec3{toward, .42f * d.y + r.range(-.16f, .16f), 0} * .62f;
        float girth = clampf(.0066f * tall * r.range(.85f, 1.25f), .006f, .055f), wave = r.uniform() * kTwoPi;
        Vec3 wander = radial(r.uniform() * kTwoPi) * (.013f * tall);
        auto axis = [&](float t) {
            // The foot sweeps out from the bank before the stem straightens toward the light.
            float sweep = std::pow(std::max(0.f, t), 1.15f) * (1.18f - .30f * t);
            return foot + lean * (tall * sweep) + up * (tall * t) + wander * std::sin(6.5f * t + wave) * t;
        };
        auto radius = [&](float t) { return std::max(.0016f, girth * std::pow(std::max(0.f, 1.02f - t), .75f)); };
        MaterialId skin = lost ? dead : bark;
        float reach = lost ? r.range(.35f, .7f) : 1;
        int node = graph.add_node({axis(0) - up * .34f - lean * .25f, girth * 1.1f, -1, skin, stem_part, 0, 1, .4f});
        constexpr int steps = 14;
        for (int i = 0; i <= steps; ++i) {
            float t = reach * i / steps;
            node = graph.add_node({axis(t), radius(t) * (i ? 1 : 1.25f), node, skin, stem_part, 0, 1, i < 2 ? .4f : 0});
        }
        float clear = lerpf(.36f, .16f, light), turn = r.uniform() * kTwoPi;
        int count = std::max(4, int(4.4f * tall * (1 - clear)));
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("branch", i));
            float jitter = b.uniform();
            float t = clear + (.97f - clear) * (i + jitter) / count;
            if (t > reach) break;
            float around = turn + i * golden, dome = std::sqrt(std::max(.08f, 1 - std::pow((t - .45f) / .60f, 2.f)));
            float len = .30f * tall * dome * b.range(.6f, 1.15f) * (1 + .35f * std::cos(around) * overhang);
            Vec3 dir = normalize(radial(around) + up * b.range(.25f, .8f));
            if (lost) {
                if (b.chance(.6f)) snags.add_strand({axis(t), axis(t) + dir * (.2f * len), axis(t) + dir * (.45f * len)}, {.005f, .003f, .0012f});
                continue;
            }
            branch(key.child("limb", i), axis(t), dir, len, std::min(.6f * radius(t), .014f));
        }
        if (lost) return;
        for (int i = 0; i < 4; ++i) spray(r, axis(1 - .04f * i), normalize(radial(turn + i * golden) + up * .6f), r.range(.8f, 1.05f));
    }

    void suckers() {
        int count = int(9 * half_length);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("sucker", i));
            Vec2 d = r.disk();
            Vec3 foot{.42f * d.x, .95f * half_length * d.y, 0};
            float tall = height * r.range(.10f, .26f);
            Vec3 tip = foot + up * tall + Vec3{r.range(-.1f, .35f) * tall, r.range(-.2f, .2f) * tall, 0};
            limbs.add_strand({foot - up * .15f, foot, lerp(foot, tip, .5f) + up * (.05f * tall), tip}, {.0055f, .005f, .0035f, .0015f});
            int n = std::max(2, int(tall / .13f));
            for (int k = 0; k < n; ++k) {
                float t = .3f + .7f * (k + r.uniform()) / n;
                spray(r, lerp(foot, tip, t), normalize(radial(k * golden + i) + up * .4f), r.range(.7f, 1.f));
            }
        }
    }

    void grow() {
        prototypes();
        TubeGraph graph;
        graph.name = "Leaning stems";
        for (int i = 0; i < stems; ++i) stem(graph, i);
        suckers();
        TubeMeshOptions o;
        o.radial_segments_base = 16;
        o.radial_segments_min = 6;
        o.subdivisions_per_segment = 2;
        o.bark_ridge_depth = .02f;
        o.bark_ridge_freq = 5;
        o.root_flare_height = .25f;
        auto bole = geom_ops::mesh_tube_graph(graph, o, seed.child("bark"));
        bole.vertex_albedo.reserve(bole.positions.size());
        Vec3 pale = willow ? Vec3{.150f, .128f, .090f} : Vec3{.205f, .200f, .180f};
        for (size_t i = 0; i < bole.positions.size(); ++i) {
            Vec3 p = bole.positions[i];
            auto& a = bole.attrs[i];
            // Crusts of white lichen mottle alder bark, and floods leave the foot of each stem dark with silt and moss.
            float patch = fbm(p * Vec3{9, 9, 4.5f}, 3), ring = gradient_noise(p * Vec3{26, 26, 88});
            Vec3 c = pale * (1 + .35f * patch);
            if (!willow) c = lerp(c, {.40f, .40f, .37f}, .7f * smoothstep(.06f, .28f, patch));
            c = lerp(c, pale * .42f, .6f * smoothstep(.2f, .45f, ring));
            float foot = 1 - smoothstep(.10f, .75f, p.z + .5f * patch);
            c = lerp(c, lerp(Vec3{.060f, .050f, .036f}, Vec3{.042f, .060f, .016f}, smoothstep(-.1f, .25f, patch)), .8f * foot);
            bole.vertex_albedo.emplace_back(c, .33f - .10f * foot);
            a.height_above_ground = std::max(0.f, p.z);
            a.moisture = .5f * env.moisture * foot;
        }
        out.meshes.push_back(std::move(bole));
        for (auto* c : {&limbs, &snags})
            if (!c->empty()) out.curves.push_back(std::move(*c));
        forest_hint(out, height, 2 * half_length + .3f * height);
        out.estimated_mass_kg = stems * 520 * kPi * std::pow(.0066f * height, 2.f) * height * .4f;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "riparian_alder_thicket";
    out.category = "vegetation.tree";
    Thicket(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("riparian_alder_thicket", "vegetation.tree",
                    "Streamside clump of leaning alder or willow stems that reach out over the water along +X", generate)
