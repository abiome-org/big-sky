#include "../broadleaf_sapling_juvenile/plant_kit.hpp"

namespace {
using namespace sierra;
using namespace sierra::plantkit;

// Tussocks of sedge and rush on a wet bank. Dead leaves of past years hang below the green ones.
struct Clump {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId blade_part = out.register_part("Sedge blades", "vegetation.grass");
    PartId rush_part = out.register_part("Rush stems", "vegetation.grass");
    PartId thatch_part = out.register_part("Old leaves", "vegetation.grass");
    PartId head_part = out.register_part("Spikes and panicles", "vegetation.grass");
    PartId base_part = out.register_part("Tussock base", "vegetation.root");
    MaterialId green, golden_blade, rush, straw, spike, base_mat;
    CurveSet blades, turning, stems, thatch, heads;
    float height, width;
    std::string kind;

    Clump(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env), kind(params.get_string("species", "mixed")) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(.72f, .98f) * (.75f + .4f * env.age)), .2f, 1.8f);
        width = clampf(params.get_float("width", 1.25f * height * r.range(.9f, 1.15f)), .2f, 3);
        auto& lib = out.custom_materials;
        float cured = saturate(smoothstep(.62f, .86f, env.season) + (1 - smoothstep(.12f, .28f, env.season)));
        auto blade = [&](const char* name, Vec3 c, float nir, float coat) {
            return leaf_material(lib, name, c, nir, c * Vec3{.85f, 1.05f, .45f}, coat, .5f);
        };
        green = blade("Sedge blade", lerp(Vec3{.044f, .082f, .021f}, {.21f, .155f, .062f}, .8f * cured), .46f, .10f);
        golden_blade = blade("Yellowing sedge", lerp(Vec3{.105f, .118f, .032f}, {.27f, .19f, .080f}, cured), .44f, .06f);
        rush = blade("Rush stem", lerp(Vec3{.036f, .070f, .025f}, {.14f, .115f, .050f}, .6f * cured), .42f, .14f);
        straw = blade("Sedge straw", {.235f, .172f, .090f}, .38f, .02f);
        spike = wood_material(lib, B::PonderosaNeedleDry, "Sedge spike", {.105f, .062f, .030f}, .30f, .85f, .1f, 200);
        base_mat = wood_material(lib, B::PineDuffLitter, "Tussock base", {.085f, .058f, .032f}, .20f, .95f, .4f, 90);
        blades = strands("Green blades", green, blade_part, Type::FlatLinear);
        turning = strands("Yellowing blades", golden_blade, blade_part, Type::FlatLinear);
        thatch = strands("Hanging straw", straw, thatch_part, Type::FlatLinear);
        stems = strands("Rush stems", rush, rush_part, Type::FlatLinear);
        heads = strands("Fruiting heads", spike, head_part, Type::FlatLinear);
    }

    // A strap that rises, bends under its own weight and may touch the ground again.
    void strap(CurveSet& set, Rng& r, Vec3 foot, Vec3 dir, float len, float lift, float sag, float w) {
        constexpr int steps = 7;
        std::vector<Vec3> p{foot - up * .05f};
        std::vector<float> radii{w * .8f};
        Vec3 at = foot;
        float turn = r.range(-.35f, .35f);
        Vec3 across = cross(up, dir);
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps, angle = lift - sag * t * t;
            p.push_back(at);
            radii.push_back(w * std::pow(std::max(.02f, 1 - t), .45f) * (.75f + .25f * smoothstep(0, .2f, t)));
            at += (normalize(dir + across * (turn * t)) * std::cos(angle) + up * std::sin(angle)) * (len / steps);
            at.z = std::max(at.z, .012f);
        }
        set.add_strand(p, radii, r.range(-.7f, .7f));
    }

    void sedge(Seed key, Vec3 heart, float size) {
        Rng r(key);
        float spread = .20f * size;
        int count = int(430 * std::pow(size, .8f));
        for (int i = 0; i < count; ++i) {
            Vec2 d = r.disk();
            float rank = length(d), a = std::atan2(d.y, d.x) + r.range(-.5f, .5f);
            Vec3 foot = heart + Vec3{d.x, d.y, 0} * spread;
            foot.z = .10f * size * (1 - rank * rank);
            float len = size * r.range(.85f, 1.4f), lift = lerpf(1.50f, .92f, rank) + r.range(-.12f, .12f);
            float sag = r.range(1.1f, 2.2f) + .6f * rank + .7f * env.snow_load, w = r.range(.0016f, .0034f);
            strap(r.chance(.20f + .25f * env.weathering) ? turning : blades, r, foot, radial(a), len, lift, sag, w);
        }
        for (int i = 0; i < count / 3; ++i) {
            float a = r.uniform() * kTwoPi;
            Vec3 foot = heart + radial(a) * (spread * r.range(.6f, 1.1f)) + up * (.03f * size);
            float len = size * r.range(.45f, .95f), lift = r.range(.1f, .8f), sag = r.range(1.2f, 2.4f), w = r.range(.0012f, .0026f);
            strap(thatch, r, foot, radial(a + r.range(-.6f, .6f)), len, lift, sag, w);
        }
        // Flowering culms rise just above the leaves and nod under their spikes.
        int culms = int(16 * size * smoothstep(.25f, .4f, env.season));
        for (int i = 0; i < culms; ++i) {
            float a = r.uniform() * kTwoPi, len = size * r.range(1.0f, 1.3f), lean = r.range(.10f, .40f);
            Vec3 foot = heart + radial(a) * (.5f * spread), tip = foot + up * (len * .94f) + radial(a) * (lean * len);
            Vec3 mid = lerp(foot, tip, .55f) + up * (.05f * len) - radial(a) * (.07f * len);
            turning.add_strand({foot, mid, tip}, {.0014f, .0012f, .0008f});
            for (int k = 0; k < 4; ++k) {
                Vec3 q = lerp(mid, tip, 1 - .17f * k), hang = radial(a) * .7f - up * (.35f + .3f * k);
                float l = r.range(.022f, .042f);
                heads.add_strand({q, q + hang * (.5f * l), q + hang * l}, {.0024f, .0034f, .0014f}, r.range(-.6f, .6f));
            }
        }
        mound(heart, spread * 1.15f, .10f * size, key);
    }

    void rushes(Seed key, Vec3 heart, float size) {
        Rng r(key);
        float spread = .13f * size;
        int count = int(210 * size);
        for (int i = 0; i < count; ++i) {
            Vec2 d = r.disk();
            Vec3 foot = heart + Vec3{d.x, d.y, 0} * spread, dir = radial(std::atan2(d.y, d.x) + r.range(-.5f, .5f));
            float len = size * r.range(.7f, 1.12f), lean = r.range(.03f, .34f) * (.4f + length(d)), w = r.range(.0012f, .0021f);
            bool broken = r.chance(.06f + .2f * env.wind_damage);
            Vec3 tip = foot + up * (len * (1 - .3f * lean)) + dir * (lean * len);
            Vec3 mid = lerp(foot, tip, .5f) + up * (.03f * len) - dir * (.06f * lean * len);
            float tint = r.range(-.6f, .6f);
            if (broken) {
                tip = mid + dir * (.4f * len) - up * (.25f * len);
                tip.z = std::max(.01f, tip.z);
            }
            (r.chance(.13f) ? thatch : stems).add_strand({foot - up * .05f, foot, mid, tip}, {w, w, w * .9f, w * .3f}, tint);
            if (broken || !r.chance(.4f)) continue;
            // The brown panicle bursts from the side of the stem, a hand below its tip.
            Vec3 q = lerp(mid, tip, .66f);
            for (int k = 0; k < 9; ++k) {
                Vec3 e = normalize(dir + r.unit_sphere() * .9f + up * .5f);
                float l = r.range(.012f, .032f);
                heads.add_strand({q, q + e * (.7f * l), q + e * l}, {.0005f, .0011f, .0016f}, r.range(-.6f, .8f));
            }
        }
        mound(heart, spread * 1.2f, .05f * size, key);
    }

    // Matted roots and leaf bases carry each tussock and reach below the bank.
    void mound(Vec3 heart, float radius, float rise, Seed key) {
        RockOptions o{.subdivisions = 3, .fracture_planes = 0, .fracture_strength = 0, .ridge_strength = .22f, .micro_roughness = .10f,
                      .flatten_bottom = 0, .material = base_mat, .part = base_part};
        auto m = geom_ops::make_displaced_rock(key.child("mound"), {radius, radius, rise + .16f}, o);
        Mesh placed;
        placed.default_material = base_mat;
        placed.default_part = base_part;
        geom_ops::append_mesh(placed, m, Mat4::translation(heart - up * .15f));
        out.meshes.push_back(std::move(placed));
    }

    void grow() {
        int count = kind == "mixed" ? 5 : 4;
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("site", i));
            float dist = i ? .5f * width * r.range(.45f, .95f) : 0, a = i * golden + r.range(-.4f, .4f);
            Vec3 heart = radial(a) * dist;
            float size = height * (i ? r.range(.55f, .92f) : 1);
            bool reedy = kind == "rush" || (kind == "mixed" && i % 2 == 1);
            Seed key = seed.child("tussock", i);
            reedy ? rushes(key, heart, size * 1.08f) : sedge(key, heart, size);
        }
        for (auto* c : {&blades, &turning, &thatch, &stems, &heads})
            if (!c->empty()) out.curves.push_back(std::move(*c));
        forest_hint(out, height, width);
        out.terrain_hint.ground_material = out.terrain_hint.accent_material = mat_id(B::DampSoil);
        out.estimated_mass_kg = 3.2f * width * width * height;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "riparian_sedge_rush_clump";
    out.category = "vegetation.herbaceous";
    Clump(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("riparian_sedge_rush_clump", "vegetation.herbaceous", "Arching sedge and rush tussocks of a wet stream bank", generate)
