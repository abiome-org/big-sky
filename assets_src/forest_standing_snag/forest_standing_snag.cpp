#include "dead_wood.hpp"

namespace {
using namespace sierra;
using namespace sierra::plantkit;

struct Snag {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    DeadWood skin;
    PartId limb_part = out.register_part("Broken limbs", "tree.deadwood");
    PartId fungus_part = out.register_part("Bracket fungi", "vegetation.fungus");
    MaterialId limb_wood, conk;
    float height, girth, decay, lean, wave, heading;
    struct Hole {
        float z, angle, wide, tall;
    };
    std::vector<Hole> holes;

    Snag(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env) : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        decay = saturate(params.get_float("decay", .15f + .75f * env.weathering));
        height = clampf(params.get_float("height", r.range(12.f, 17.f) * lerpf(1.1f, .62f, decay)), 1.5f, 40);
        girth = .5f * clampf(params.get_float("dbh", .26f + .030f * height * r.range(.85f, 1.3f)), .08f, 1.8f);
        lean = std::tan(deg_to_rad(clampf(params.get_float("lean_deg", 0), 0, 25)));
        wave = r.uniform() * kTwoPi;
        heading = r.uniform() * kTwoPi;
        skin.noise = r.unit_sphere() * 21;
        skin.bark_cover = clampf(.86f - .95f * decay, 0, .9f);
        skin.moss_cover = saturate(.10f + .45f * env.moisture);
        skin.weathering = saturate(.35f + .7f * decay);
        skin.char_level = env.burn_severity;
        skin.materials(out.custom_materials);
        skin.wood_part = out.register_part("Silvered bole", "tree.deadwood");
        skin.bark_part = out.register_part("Peeling bark", "tree.bark");
        skin.moss_part = out.register_part("Moss at the foot", "vegetation.moss");
        limb_wood = wood_material(out.custom_materials, B::WeatheredTimber, "Dead limb", lerp({.150f, .125f, .100f}, {.225f, .208f, .180f}, decay), .36f, .92f, .24f, 90);
        conk = wood_material(out.custom_materials, B::LimeMortar, "Bracket fungus", {.150f, .098f, .056f}, .33f, .7f, .12f, 70);
        // Woodpeckers open the softened upper bole.
        int count = 1 + int(5 * decay);
        for (int i = 0; i < count; ++i) {
            float z = height * r.range(.32f, .9f), angle = heading + r.normal(0, .5f);
            bool nest = r.chance(.35f);
            holes.push_back({z, angle, nest ? .045f : r.range(.03f, .06f), nest ? .055f : r.range(.07f, .16f)});
        }
    }

    Vec3 axis(float z) const {
        float t = z / height;
        Vec3 sway = radial(heading + 1) * (.008f * height * std::sin(3.4f * t + wave) * std::max(0.f, t));
        return Vec3{lean * std::max(0.f, z), 0, z} + sway;
    }
    float radius(float z) const {
        float t = saturate(z / height);
        // The crown broke out where the stem still had half of its girth.
        float body = girth * lerpf(1, .50f, std::pow(t, .9f)) * (1 + .22f * std::exp(-2.6f * std::max(0.f, z) / (3 * girth)));
        return body * (z < 0 ? 1 + .35f * std::min(1.f, -z / .35f) : 1);
    }
    float flare(float z, float angle) const {
        float lobes = std::pow(.5f + .5f * std::cos(5 * angle + 1.1f * std::sin(2 * angle + wave) + wave), 1.6f);
        return .62f * lobes * std::exp(-std::max(0.f, z) / (1.5f * girth));
    }
    // The break rises to one splintered side.
    float top(float angle) const {
        Vec3 q = skin.noise + radial(angle) * 2.2f;
        float side = .5f + .5f * std::cos(angle - heading);
        float slab = girth * (2.4f * side * side * side + 1.3f * gradient_noise(q)), teeth = gradient_noise(q * 6);
        return height + slab + 2.2f * girth * std::max(0.f, teeth) * (.3f + side);
    }

    DeadWood::Skin surface(float z, float angle, float rad) const {
        float foot = std::exp(-std::max(0.f, z) / .55f), north = .5f + .5f * std::sin(angle);
        auto s = skin.at(z, angle, rad, .80f * foot + .24f * north * std::exp(-z / 3.f) - .12f, .30f * std::exp(-z / (.16f * height)));
        for (auto& h : holes) {
            float across = std::remainder(angle - h.angle, kTwoPi) * rad / h.wide, high = (z - h.z) / h.tall;
            float d = std::sqrt(across * across + high * high), pit = 1 - smoothstep(.72f, 1.05f, d);
            if (pit <= 0) continue;
            s.relief = lerpf(s.relief, -.55f * rad, pit);
            s.color = mix(mix(s.color, DeadWood::sapwood, smoothstep(1.4f, 1.f, d)), Vec4{.014f, .010f, .008f, .04f}, pit);
            s.material = skin.wood;
        }
        return s;
    }

    void bole() {
        int rows = std::clamp(int(height * 15), 90, 260), sides = std::clamp(int(girth * 230), 44, 88);
        constexpr float depth = .35f;
        out.meshes.push_back(skin_sheet("Standing bole", rows, sides, [&](float s, float t) {
            float angle = -t * kTwoPi, z = lerpf(-depth, top(angle), s), rad = radius(z);
            rad *= 1 + flare(z, angle);
            auto k = surface(z, angle, rad);
            SkinVertex v;
            // The seam closes because t = 0 and t = 1 evaluate the same angle.
            if (t == 1) angle = 0;
            v.p = axis(z) + radial(angle) * std::max(.01f, rad + k.relief);
            v.color = k.color;
            v.material = k.material;
            v.part = k.part;
            v.moisture = .3f * env.moisture * std::exp(-std::max(0.f, z) / .4f);
            return v;
        }));
        out.meshes.push_back(skin_sheet("Splintered top", 12, sides, [&](float s, float t) {
            float angle = -t * kTwoPi, z = top(angle), rad = radius(z);
            auto k = surface(z, angle, rad);
            if (t == 1) angle = 0;
            float rho = 1 - .98f * s, fibre = gradient_noise(skin.noise + radial(angle) * (rho * 40 * girth));
            // Heart rot hollows the core below the shell of sound wood.
            float hollow = girth * (.4f + 3.f * decay) * smoothstep(.9f, .45f, rho);
            SkinVertex v;
            v.p = axis(z) + radial(angle) * (rho * std::max(.01f, rad + k.relief));
            v.p.z += -hollow + .10f * fibre * smoothstep(0.f, .1f, s);
            v.color = mix(mix(DeadWood::sapwood, DeadWood::silver, .5f + .5f * fibre), DeadWood::check, .8f * smoothstep(.8f, .4f, rho));
            v.material = skin.wood;
            v.part = skin.wood_part;
            return v;
        }));
    }

    void limbs() {
        TubeGraph graph;
        graph.name = "Broken limbs";
        auto twigs = strands("Dead branches", limb_wood, limb_part);
        Rng r(seed.child("limbs"));
        int count = int(height * lerpf(4.6f, 2.4f, decay));
        float start = .22f;
        for (int i = 0; i < count; ++i) {
            Rng b(seed.child("limb", i));
            float jitter = b.uniform();
            float t = start + (.97f - start) * std::pow((i + jitter) / count, .8f), z = t * height;
            float angle = heading + i * golden + b.range(-.4f, .4f), rad = radius(z);
            Vec3 dir = radial(angle), across = cross(up, dir), from = axis(z) + dir * (.55f * rad);
            // Whole limbs last near the top. Lower down only stubs are left.
            float whole = b.chance((1 - .62f * decay) * smoothstep(.15f, .6f, t)) ? 1.f : 0.f;
            float len = whole > 0 ? height * b.range(.07f, .19f) * (1.3f - t) + .4f : b.range(.08f, .45f) * (.5f + 2 * girth);
            float base = clampf(rad * b.range(.14f, .30f), .010f, .075f), droop = b.range(-.10f, .45f);
            int node = graph.add_node({from, base * 1.25f, -1, limb_wood, limb_part, 1});
            constexpr int steps = 5;
            float bend = b.range(-.2f, .2f);
            Path limb{{from}, {base}};
            for (int k = 1; k <= steps; ++k) {
                float u = float(k) / steps;
                Vec3 p = from + dir * (len * u) + up * (len * (.18f * u - droop * u * u)) + across * (len * bend * u * u + .03f * len * std::sin(7 * u + i));
                float w = std::max(.0025f, base * lerpf(1, whole > 0 ? .22f : .72f, u));
                node = graph.add_node({p, w, node, limb_wood, limb_part, 1});
                limb.points.push_back(p);
                limb.radii.push_back(w);
            }
            if (whole <= 0) continue;
            int side = int(len * lerpf(7.f, 2.f, decay));
            for (int k = 0; k < side; ++k) {
                float u = b.range(.25f, .98f), hand = k % 2 ? 1.f : -1.f, l = len * (1.1f - u) * b.range(.2f, .5f);
                Vec3 d = normalize(limb.direction(u) + across * hand + up * b.range(-.4f, .3f)), p = limb.at(u);
                twigs.add_strand({p, p + d * (.5f * l) - up * (.03f * l), p + d * l - up * (.12f * l)}, {.45f * limb.radius(u), .0035f, .0012f}, b.range(-.6f, .6f));
            }
        }
        TubeMeshOptions o;
        o.radial_segments_base = 9;
        o.radial_segments_min = 5;
        o.subdivisions_per_segment = 1;
        o.bark_ridge_depth = .06f;
        o.bark_ridge_freq = 5;
        auto mesh = geom_ops::mesh_tube_graph(graph, o, seed.child("limb bark"));
        for (size_t i = 0; i < mesh.positions.size(); ++i) {
            mesh.attrs[i].color_jitter = clampf(1.5f * gradient_noise(mesh.positions[i] * 14), -1, 1);
            mesh.attrs[i].height_above_ground = std::max(0.f, mesh.positions[i].z);
        }
        out.meshes.push_back(std::move(mesh));
        if (!twigs.empty()) out.curves.push_back(std::move(twigs));
    }

    // Strips of bark that have let go at the top and lean away from the stem.
    void peelings() {
        int count = int(9 * (1 - std::abs(2 * decay - .9f)));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("peel", i));
            float z = height * r.range(.04f, .5f), angle = r.uniform() * kTwoPi, len = r.range(.35f, 1.3f), wide = r.range(.05f, .13f), out_lean = r.range(.10f, .4f);
            Vec3 shift = r.unit_sphere() * 9;
            for (int face = 0; face < 2; ++face)
                out.meshes.push_back(skin_sheet("Hanging bark strip", 14, 5, [&](float s, float t) {
                    float u = 2 * (face ? 1 - t : t) - 1, zz = z + len * s, rad = radius(zz) * (1 + flare(zz, angle));
                    float ragged = 1 + .5f * gradient_noise(shift + Vec3{u, 6 * s, 0}), a = angle - u * wide * ragged / rad;
                    float away = out_lean * len * s * s + (face ? .004f : .016f), grit = gradient_noise(shift + Vec3{u * 6, s * 30, 2});
                    SkinVertex v;
                    v.p = axis(zz) + radial(a) * (rad + .012f + away);
                    v.color = face ? DeadWood::inner * (1 + .5f * grit) : mix(DeadWood::furrow, DeadWood::ridge, saturate(.6f + grit));
                    v.material = skin.bark;
                    v.part = skin.bark_part;
                    return v;
                }));
        }
    }

    void brackets() {
        int count = int(7 * decay * env.moisture + 2 * decay);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("conk", i));
            float z = r.range(.3f, .45f * height), angle = heading + 2 + r.normal(0, .6f), size = r.range(.05f, .13f);
            auto m = geom_ops::make_displaced_rock(seed.child("conk shape", i), Vec3{.8f, 1, .34f} * size, {.subdivisions = 2, .fracture_planes = 0,
                .fracture_strength = 0, .ridge_strength = .12f, .micro_roughness = .03f, .flatten_bottom = .5f, .material = conk, .part = fungus_part});
            Mesh placed;
            placed.default_material = conk;
            placed.default_part = fungus_part;
            geom_ops::append_mesh(placed, m, Mat4::translation(axis(z) + radial(angle) * (radius(z) + .2f * size)) * Mat4::rotation_z(angle));
            out.meshes.push_back(std::move(placed));
        }
    }

    void grow() {
        bole();
        limbs();
        peelings();
        brackets();
        forest_hint(out, height, .3f * height);
        out.estimated_mass_kg = 380 * kPi * girth * girth * height * .5f;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "forest_standing_snag";
    out.category = "vegetation.deadwood";
    Snag(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("forest_standing_snag", "vegetation.deadwood", "Weathered unburned snag with peeling bark, broken limbs and woodpecker holes", generate)
