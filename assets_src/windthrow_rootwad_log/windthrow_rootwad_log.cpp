#include "../forest_standing_snag/dead_wood.hpp"

namespace {
using namespace sierra;
using namespace sierra::plantkit;

constexpr int seedling_forms = 4, moss_forms = 3;

// A tree the wind threw. The plate of roots and soil stands on edge at the origin with its torn underside
// toward -X, and the stem lies along +X, so +X points downwind.
struct Windthrow {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    DeadWood skin;
    PartId root_part = out.register_part("Torn roots", "tree.root");
    PartId plate_part = out.register_part("Soil held by the roots", "tree.root");
    PartId limb_part = out.register_part("Broken limbs", "tree.deadwood");
    PartId seedling_part = out.register_part("Nurse-log seedlings", "tree.foliage");
    MaterialId root_bark, earth, limb_wood, moss_shoot, needle, stone;
    float len, girth, plate, decay, hub, nurse;
    Vec3 noise;

    Windthrow(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env) : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        len = clampf(params.get_float("length", r.range(9.5f, 12.5f)), 3, 26);
        girth = .5f * clampf(params.get_float("diameter", .16f + .032f * len * r.range(.85f, 1.15f)), .14f, 1.4f);
        plate = .5f * clampf(params.get_float("plate", 4.6f * girth + 1.0f + r.range(-.2f, .3f)), .5f, 5);
        decay = saturate(params.get_float("decay", .15f + .6f * env.age));
        nurse = clampf(params.get_float("seedlings", 1), 0, 3) * smoothstep(.2f, .65f, decay) * (1 - env.burn_severity);
        hub = .60f * plate;
        noise = r.unit_sphere() * 19;
        skin.noise = noise;
        skin.bark_cover = clampf(1.08f - .66f * decay, .2f, 1);
        skin.moss_cover = saturate(.12f + .48f * decay + .30f * env.moisture) * (1 - env.burn_severity);
        skin.weathering = saturate(.2f + .7f * decay);
        skin.char_level = env.burn_severity;
        auto& lib = out.custom_materials;
        skin.materials(lib);
        skin.wood_part = out.register_part("Bare stem", "tree.deadwood");
        skin.bark_part = out.register_part("Furrowed bark", "tree.bark");
        skin.moss_part = out.register_part("Moss carpet", "vegetation.moss");
        root_bark = wood_material(lib, B::PonderosaBarkFissure, "Earth-stained root", {.120f, .076f, .046f}, .25f, .92f, .3f, 70);
        earth = wood_material(lib, B::SierraSoil, "Root plate soil", {.112f, .076f, .048f}, .21f, .97f, .55f, 30);
        stone = wood_material(lib, B::SierraGranite, "Lifted stone", {.185f, .175f, .155f}, .24f, .82f, .2f, 30);
        limb_wood = wood_material(lib, B::WeatheredTimber, "Snapped limb", lerp({.13f, .10f, .075f}, {.215f, .195f, .168f}, decay), .34f, .92f, .24f, 90);
        moss_shoot = leaf_material(lib, "Moss shoot", {.050f, .080f, .013f}, .44f, {.030f, .055f, .007f}, .03f, .85f);
        needle = leaf_material(lib, "Seedling needle", {.040f, .078f, .022f}, .48f, {.022f, .050f, .010f}, .08f, .55f);
    }

    float radius(float x) const { return girth * lerpf(1, .52f, saturate(x / len)) * (1 + .55f * std::exp(-x / (1.4f * girth))); }
    // The plate holds the butt off the ground, and the stem comes down to lie on it further along.
    Vec3 axis(float x) const {
        float rest = .72f * radius(x), t = saturate(x / (.62f * len));
        float z = lerpf(hub, rest, t * (1.35f - .35f * t));
        return {x, .012f * len * std::sin(2.4f * x / len + noise.x), std::max(z, rest)};
    }

    // The lower rim was crushed into the ground as the stem went over.
    static Vec3 settled(Vec3 p) { return {p.x, p.y, p.z < 0 ? -.35f * (1 - std::exp(p.z / .35f)) : p.z}; }

    float outline(float angle) const {
        Vec3 q = noise + radial(angle) * 1.4f;
        return plate * (1 + .30f * gradient_noise(q) + .13f * gradient_noise(q * 3.3f) + .05f * gradient_noise(q * 9));
    }

    // Both faces of the plate share this lens. The outer face carries the soil that came up with the roots.
    void root_plate() {
        int rings = 44, sides = 120;
        for (int face = 0; face < 2; ++face)
            out.meshes.push_back(skin_sheet(face ? "Lifted forest floor" : "Torn root plate", rings, sides, [&](float s, float t) {
                float angle = (face ? 1 : -1) * t * kTwoPi, edge = outline(angle), rho = std::max(.004f, s);
                if (t == 1) angle = 0;
                Vec3 rim{0, std::cos(angle), std::sin(angle)};
                Vec3 q = noise + rim * (rho * edge) + Vec3(4.f * face);
                float clod = fbm(q * 2.6f, 4), crumb = gradient_noise(q * 13), grit = gradient_noise(q * 34);
                // Soil falls out of the plate over the years and leaves the roots bare.
                float thick = plate * (.24f + .10f * (1 - decay)) * std::sqrt(std::max(0.f, 1 - std::pow(rho, 2.6f)));
                float ridge = std::pow(.5f + .5f * std::cos(9 * angle + 2.2f * gradient_noise(q * .8f)), 3.f) * smoothstep(.1f, .4f, rho);
                SkinVertex v;
                // Both faces meet at the rim, which closes the plate.
                float open = std::sqrt(std::max(0.f, 1 - std::pow(rho, 10.f)));
                float bulge = open * (face ? .06f + .35f * thick + .04f * clod : -.06f - thick * (1 + .5f * clod) - .05f * ridge - .035f * crumb);
                v.p = settled(Vec3{bulge, 0, hub} + rim * (rho * edge));
                float dry = saturate(.45f + .8f * clod + .4f * decay);
                Vec4 soil = mix(Vec4{.062f, .040f, .026f, .13f}, Vec4{.150f, .108f, .070f, .27f}, dry) * (1 + .5f * grit + .3f * crumb);
                Vec4 floor = mix(Vec4{.120f, .078f, .046f, .20f}, DeadWood::moss_bright, saturate(.35f + 1.6f * clod) * skin.moss_cover);
                v.color = face ? floor * (1 + .4f * grit) : mix(soil, DeadWood::moss_deep, .7f * skin.moss_cover * smoothstep(.05f, .35f, clod + .5f * rim.z));
                v.material = earth;
                v.part = plate_part;
                v.moisture = .3f * env.moisture * (1 - dry);
                return v;
            }));
        // Stones stay locked between the roots.
        for (int i = 0; i < 16; ++i) {
            Rng r(seed.child("stone", i));
            float angle = r.uniform() * kTwoPi, rho = .9f * std::sqrt(r.uniform()), size = r.range(.035f, .12f) * (.5f + .4f * plate);
            Vec3 p = Vec3{-plate * .27f * std::sqrt(1 - rho * rho), 0, hub} + Vec3{0, std::cos(angle), std::sin(angle)} * (rho * outline(angle));
            float a = r.range(.6f, 1.f), b = r.range(.5f, .9f);
            auto m = geom_ops::make_displaced_rock(seed.child("stone shape", i), Vec3{a, 1, b} * size, {.subdivisions = 2, .material = stone, .part = plate_part});
            Mesh placed;
            placed.default_material = stone;
            placed.default_part = plate_part;
            geom_ops::append_mesh(placed, m, Mat4::translation(p) * Mat4::rotation_x(r.uniform() * kTwoPi));
            out.meshes.push_back(std::move(placed));
        }
    }

    void roots() {
        TubeGraph graph;
        graph.name = "Lateral roots";
        auto fine = strands("Hanging rootlets", root_bark, root_part);
        int count = 17;
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("root", i));
            float angle = (i + r.range(-.35f, .35f)) * kTwoPi / count, reach = outline(angle) * r.range(.85f, 1.42f);
            float base = girth * r.range(.22f, .48f), wave = r.uniform() * kTwoPi, curl = r.range(-.5f, .5f);
            int node = -1;
            constexpr int steps = 9;
            Path root;
            for (int k = 0; k <= steps; ++k) {
                float t = float(k) / steps, a = angle + curl * t * t + .10f * std::sin(6 * t + wave);
                Vec3 rim{0, std::cos(a), std::sin(a)};
                // Roots leave the butt, follow the torn face and whip free beyond the rim.
                float back = -plate * lerpf(.10f, .30f, smoothstep(0, .35f, t)) * (1 - .55f * smoothstep(.6f, 1.f, t)) - .12f * std::sin(5 * t + wave) * t;
                Vec3 p = Vec3{back, 0, hub} + rim * (reach * t) - up * (.10f * reach * smoothstep(.7f, 1.f, t));
                p = settled(p);
                float w = std::max(.006f, base * std::pow(1 - .93f * t, 1.25f));
                node = graph.add_node({p, w, node, root_bark, root_part, uint8_t(node < 0 ? 0 : 1)});
                root.points.push_back(p);
                root.radii.push_back(w);
            }
            for (int k = 0; k < 13; ++k) {
                float t = r.range(.3f, 1.f), l = r.range(.12f, .60f) * (.5f + .3f * plate);
                Vec3 p = root.at(t), d = normalize(root.direction(t) * .6f + r.unit_sphere() + Vec3{-.4f, 0, 0});
                if (p.z < .1f) continue;
                Vec3 mid = p + d * (.45f * l) - up * (.10f * l), tip = p + d * (.75f * l) - up * (.45f * l);
                fine.add_strand({p, mid, lerp(mid, tip, .6f) + r.unit_sphere() * (.05f * l), tip}, {std::min(.010f, .5f * root.radius(t)), .0045f, .0028f, .0010f}, r.range(-.8f, .6f));
            }
        }
        TubeMeshOptions o;
        o.radial_segments_base = 14;
        o.radial_segments_min = 6;
        o.subdivisions_per_segment = 2;
        o.bark_ridge_depth = .09f;
        o.bark_ridge_freq = 5;
        auto mesh = geom_ops::mesh_tube_graph(graph, o, seed.child("root bark"));
        for (size_t i = 0; i < mesh.positions.size(); ++i) {
            // Dry clay still smears the roots.
            float smear = fbm(mesh.positions[i] * 5.f + noise, 3);
            Vec3 c = lerp(Vec3{.120f, .076f, .046f}, Vec3{.175f, .128f, .084f}, saturate(.45f + 1.4f * smear)) * (1 + .4f * gradient_noise(mesh.positions[i] * 24));
            mesh.vertex_albedo.emplace_back(c, .27f);
        }
        out.meshes.push_back(std::move(mesh));
        out.curves.push_back(std::move(fine));
    }

    DeadWood::Skin surface(float x, float angle) const {
        // Angle 0 is the crown of the log, where rain and litter feed the moss.
        float crown = std::cos(angle);
        return skin.at(x, angle, radius(x), .46f * crown + .04f, .10f * (1 - crown));
    }
    Vec3 rim(float angle) const { return {0, std::sin(angle), std::cos(angle)}; }
    float end(float angle) const {
        Vec3 q = noise + rim(angle) * 1.8f;
        return len + 1.5f * girth * gradient_noise(q) + girth * std::max(0.f, gradient_noise(q * 6));
    }
    Vec3 on_log(float x, float angle, float relief) const { return axis(x) + rim(angle) * (radius(x) + relief); }

    void stem() {
        int rows = std::clamp(int(len * 19), 90, 260), sides = std::clamp(int(girth * 230), 44, 76);
        out.meshes.push_back(skin_sheet("Thrown stem", rows, sides, [&](float s, float t) {
            float angle = -t * kTwoPi;
            float x = lerpf(-.05f, end(angle), s);
            auto k = surface(x, angle);
            if (t == 1) angle = 0;
            SkinVertex v;
            v.p = on_log(x, angle, k.relief);
            v.color = k.color;
            v.material = k.material;
            v.part = k.part;
            v.moisture = .25f * env.moisture * (1 - smoothstep(0, .25f, v.p.z));
            return v;
        }));
        out.meshes.push_back(skin_sheet("Shattered end", 10, sides, [&](float s, float t) {
            float angle = -t * kTwoPi, x = end(angle);
            auto k = surface(x, angle);
            if (t == 1) angle = 0;
            float rho = 1 - .98f * s, fibre = gradient_noise(noise + rim(angle) * (rho * 34 * girth));
            SkinVertex v;
            v.p = lerp(axis(x), on_log(x, angle, k.relief), rho) + Vec3{.12f * fibre * smoothstep(0.f, .15f, s) - .5f * girth * smoothstep(.8f, .3f, rho), 0, 0};
            v.color = mix(mix(DeadWood::sapwood, DeadWood::silver, .4f + .5f * fibre), DeadWood::check, .7f * smoothstep(.7f, .2f, rho));
            v.material = skin.wood;
            v.part = skin.wood_part;
            return v;
        }));
    }

    void limbs() {
        TubeGraph graph;
        graph.name = "Snapped limbs";
        auto twigs = strands("Dead twigs", limb_wood, limb_part);
        int count = int(len * lerpf(2.7f, 1.5f, decay));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("limb", i));
            float jitter = r.uniform();
            float t = .30f + .66f * (i + jitter) / count, x = t * len, angle = r.range(-1.9f, 1.9f), rad = radius(x);
            Vec3 dir = normalize(rim(angle) + Vec3{r.range(.25f, .8f), 0, 0});
            float whole = r.chance(.55f * (1 - decay) * smoothstep(.4f, .7f, t)) ? 1.f : 0.f;
            float l = whole > 0 ? r.range(.7f, 1.9f) : r.range(.08f, .5f), base = clampf(rad * r.range(.12f, .24f), .010f, .05f);
            Vec3 from = axis(x) + rim(angle) * (.6f * rad);
            int node = graph.add_node({from, 1.25f * base, -1, limb_wood, limb_part, 1});
            Path limb{{from}, {base}};
            for (int k = 1; k <= 4; ++k) {
                float u = k / 4.f, w = std::max(.003f, base * lerpf(1, whole > 0 ? .25f : .75f, u));
                Vec3 p = from + dir * (l * u + .4f * rad) - up * (.12f * l * u * u) + r.unit_sphere() * (.02f * l);
                p.z = std::max(p.z, .01f);
                node = graph.add_node({p, w, node, limb_wood, limb_part, 1});
                limb.points.push_back(p);
                limb.radii.push_back(w);
            }
            for (int k = 0; whole > 0 && k < int(5 * l); ++k) {
                float u = r.range(.3f, 1.f), tl = l * r.range(.15f, .4f);
                Vec3 p = limb.at(u), d = normalize(dir + r.unit_sphere() * .9f), tip = p + d * tl - up * (.1f * tl);
                tip.z = std::max(.005f, tip.z);
                twigs.add_strand({p, lerp(p, tip, .5f) + up * (.03f * tl), tip}, {.5f * limb.radius(u), .003f, .0012f}, r.range(-.6f, .6f));
            }
        }
        TubeMeshOptions o;
        o.radial_segments_base = 9;
        o.radial_segments_min = 5;
        o.subdivisions_per_segment = 1;
        o.bark_ridge_depth = .06f;
        out.meshes.push_back(geom_ops::mesh_tube_graph(graph, o, seed.child("limb bark")));
        if (!twigs.empty()) out.curves.push_back(std::move(twigs));
    }

    void carpet() {
        if (skin.moss_cover < .05f) return;
        uint32_t first = 0;
        for (int i = 0; i < moss_forms; ++i) {
            auto pile = strands("Moss shoots", moss_shoot, skin.moss_part, Type::FlatLinear);
            Rng r(seed.child("moss", i));
            for (int k = 0; k < 230; ++k) {
                Vec2 d = r.disk() * .055f;
                Vec3 foot{d.x, d.y, -.006f}, lean = radial(r.uniform() * kTwoPi) * r.range(.004f, .014f);
                float h = r.range(.008f, .020f), w = r.range(.0007f, .0012f);
                pile.add_strand({foot, foot + lean * .4f + up * (.7f * h), foot + lean + up * h}, {w * .8f, w, w * .25f}, r.range(-.8f, .8f));
            }
            Prototype p;
            p.name = "Moss tuft";
            p.curves.push_back(std::move(pile));
            uint32_t id = add_group(out, std::move(p));
            if (!i) first = id;
        }
        int tries = int(len * 2 * girth * 1500 * skin.moss_cover);
        for (int i = 0; i < std::min(tries, 4200); ++i) {
            Rng r(seed.child("tuft", i));
            float x = r.range(.1f, .98f * len), angle = r.normal(0, .62f);
            auto k = surface(x, angle);
            if (k.moss < .45f || std::abs(angle) > 1.9f) continue;
            Basis b = Basis::from_normal(normalize(rim(angle) + r.unit_sphere() * .2f));
            float size = r.range(.75f, 1.35f);
            Vec3 side = b.to_world(radial(r.uniform() * kTwoPi));
            out.instances[first + uint32_t(r.range_int(0, moss_forms - 1))].add(
                Mat4::from_basis(side * size, cross(b.normal, side) * size, b.normal * size, on_log(x, angle, k.relief)), leaf_light(r, r.uniform(), .2f));
        }
    }

    // Hemlock seed sprouts on the moss, above the competition and the fungi of the forest floor.
    void seedlings() {
        if (nurse <= 0) return;
        uint32_t first = 0;
        for (int i = 0; i < seedling_forms; ++i) {
            Rng r(seed.child("seedling", i));
            auto wood = strands("Seedling stem", limb_wood, seedling_part);
            auto leaves = strands("Seedling needles", needle, seedling_part, Type::FlatLinear);
            Vec3 tip{r.range(-.12f, .12f), r.range(-.12f, .12f), 1};
            auto dress = [&](Vec3 a, Vec3 b, int count, float size, bool flat) {
                wood.add_strand({a, lerp(a, b, .5f), b}, {.011f, .008f, .003f});
                Vec3 d = normalize(b - a);
                Basis f = Basis::from_normal(d);
                for (int k = 0; k < count; ++k) {
                    float t = (k + r.uniform()) / count;
                    Vec3 e = f.to_world(radial(k * golden));
                    if (flat) e.z *= .25f;
                    Vec3 p = lerp(a, b, t), q = p + normalize(e + d * .5f) * (size * r.range(.75f, 1.1f));
                    leaves.add_strand({p, lerp(p, q, .6f), q - up * (.1f * size)}, {.0038f, .0044f, .0012f}, r.range(-.6f, .6f));
                }
            };
            dress({0, 0, -.08f}, tip, 60, .075f, false);
            for (int k = 0; k < 13; ++k) {
                float t = lerpf(.12f, .92f, (k + r.uniform()) / 13);
                Vec3 a = tip * t, d = normalize(radial(k * golden) + up * r.range(-.05f, .35f));
                dress(a, a + d * (.42f * (1.1f - t) + .05f), int(56 * (1.15f - t)), .070f, true);
            }
            Prototype p;
            p.name = "Nurse-log seedling";
            p.curves.push_back(std::move(wood));
            p.curves.push_back(std::move(leaves));
            uint32_t id = add_group(out, std::move(p));
            if (!i) first = id;
        }
        int count = int(3.4f * len * nurse);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("sprout", i));
            float x = r.range(.06f, .94f) * len, angle = r.normal(0, .42f);
            if (gradient_noise(noise + Vec3{x * .9f, 0, 7}) < -.12f) continue; // seedlings come in groups
            float tall = lerpf(.07f, .46f, std::pow(r.uniform(), 2.2f)), wide = tall * r.range(.9f, 1.25f);
            auto k = surface(x, angle);
            out.instances[first + uint32_t(r.range_int(0, seedling_forms - 1))].add(
                Mat4::translation(on_log(x, angle, k.relief)) * Mat4::rotation_z(r.uniform() * kTwoPi) * Mat4::scale({wide, wide, tall}), leaf_light(r, .4f + .6f * r.uniform()));
        }
    }

    void grow() {
        root_plate();
        roots();
        stem();
        limbs();
        carpet();
        seedlings();
        forest_hint(out, 2 * plate, .8f * len);
        out.terrain_hint.preferred_camera_dist = 1.2f * len;
        out.estimated_mass_kg = 480 * kPi * girth * girth * len * .6f + 900 * plate * plate;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "windthrow_rootwad_log";
    out.category = "vegetation.deadwood";
    Windthrow(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("windthrow_rootwad_log", "vegetation.deadwood",
                    "Uprooted tree lying along +X with its root plate on edge, mossy bark and nurse-log seedlings", generate)
