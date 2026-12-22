#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
constexpr Vec3 up{0, 0, 1};
constexpr float divergence = 2.39996323f;
constexpr int fan_variants = 14;
constexpr int fertile_variants = 9;
constexpr int dead_variants = 5;
constexpr int straw_variants = 7;
constexpr int sedge_variants = 5;
constexpr int weed_variants = 4;
constexpr float water_level = -.05f;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

Mat4 orient(Vec3 base, Vec3 axis, float roll, float scale) {
    Basis f = Basis::from_normal(axis);
    Vec3 x = f.to_world(radial(roll));
    return Mat4::from_basis(x * scale, cross(f.normal, x) * scale, f.normal * scale, base);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, bool flat) {
    CurveSet c;
    c.name = name;
    c.material = mat;
    c.part = part;
    c.type = flat ? CurveSet::CurveType::FlatLinear : CurveSet::CurveType::RoundBSpline;
    return c;
}

struct Strap {
    float length = 2, width = .017f; // full width at the widest point
    float tilt = .1f;                // initial angle from vertical
    float droop = .6f;               // angle gained by the tip
    float kink_at = 2, kink = 0;     // folded blades drop sharply past kink_at
    float twist = 1;
    float brown = .1f;               // fraction of the tip that has dried
};

struct Marsh {
    AssetGeometry& out;
    const EnvState& env;
    Seed seed;
    PartId leaves = out.register_part("Cattail strap leaves", "wetland.foliage");
    PartId stalks = out.register_part("Flowering stalks", "wetland.stem");
    PartId spikes = out.register_part("Velvet seed spikes", "wetland.fruit");
    PartId fluff = out.register_part("Dispersing seed down", "wetland.fruit");
    PartId straw = out.register_part("Last year's standing and fallen blades", "wetland.deadwood");
    PartId sedges = out.register_part("Bank sedges", "ground.grass");
    PartId weed = out.register_part("Duckweed", "wetland.foliage");
    PartId pool = out.register_part("Standing water", "water.pond");
    PartId mud = out.register_part("Saturated mud", "ground.mud");
    MaterialId strap, dry, stalk, velvet, spindle, down, water, silt, lemna, sedge;
    Vec3 leaf_green, leaf_pale, leaf_tan;
    float half, height, density, autumn;
    int fans = 0, fertile = 0, deads = 0, straws = 0, tufts = 0, fronds = 0;

    Marsh(AssetGeometry& out, const EnvState& env, Seed seed, const AssetParams& params)
        : out(out), env(env), seed(seed) {
        half = .5f * clampf(params.get_float("size", 4), 1.5f, 12);
        height = clampf(params.get_float("height", 1.92f + .5f * env.age), 1, 3.2f);
        density = clampf(params.get_float("density", 1), .2f, 1.7f);
        autumn = std::max(smoothstep(.62f, .86f, env.season), 1 - smoothstep(.08f, .22f, env.season));
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        leaf_green = lerp({.058f, .104f, .036f}, {.31f, .215f, .088f}, autumn);
        leaf_pale = lerp({.215f, .235f, .115f}, {.33f, .25f, .13f}, autumn);
        leaf_tan = {.365f, .262f, .125f};
        auto leaf = lib.get(mat_id(B::LiveGrass));
        leaf.name = "Typha lamina";
        leaf.reflectance = Spectrum12::from_rgb_and_nir(leaf_green, .47f);
        leaf.transmittance = Spectrum12::from_rgb_and_nir(lerp({.034f, .074f, .010f}, {.12f, .08f, .025f}, autumn), .29f);
        leaf.weathering_tint = lerp({.085f, .115f, .045f}, {.25f, .19f, .09f}, autumn);
        leaf.roughness = .44f;
        leaf.coat_weight = .22f;
        leaf.coat_roughness = .3f;
        leaf.bump_strength = .03f;
        strap = lib.register_material(leaf);
        auto dead = lib.get(mat_id(B::DryGrass));
        dead.name = "Weathered cattail straw";
        dead.reflectance = Spectrum12::from_rgb_and_nir({.315f, .232f, .124f}, .42f);
        dead.weathering_tint = {.17f, .135f, .085f};
        dry = lib.register_material(dead);
        auto blade = lib.get(strap);
        blade.name = "Lake sedge";
        blade.reflectance = Spectrum12::from_rgb_and_nir(lerp({.068f, .125f, .027f}, {.30f, .22f, .09f}, autumn * .8f), .5f);
        sedge = lib.register_material(blade);

        auto solid = [&](const char* name, Vec3 rgb, float nir, float rough, float scale, float bump, MicroDetailType d) {
            auto m = lib.get(mat_id(B::WeatheredTimber));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.weathering_tint = rgb * .72f;
            m.roughness = rough;
            m.bump_scale = scale;
            m.bump_strength = bump;
            m.micro_detail = d;
            m.density_kg_m3 = 260;
            m.combustibility = .85f;
            return lib.register_material(m);
        };
        stalk = solid("Cattail culm", lerp({.125f, .165f, .06f}, {.34f, .25f, .12f}, autumn), .45f, .5f, 60, .05f, MicroDetailType::WoodGrain);
        velvet = solid("Pistillate velvet", {.066f, .031f, .0145f}, .235f, .97f, 420, .3f, MicroDetailType::LimeMortar);
        spindle = solid("Spent staminate spindle", {.29f, .2f, .095f}, .4f, .85f, 300, .3f, MicroDetailType::LimeMortar);
        auto silk = lib.get(mat_id(B::DryGrass));
        silk.name = "Seed down";
        silk.reflectance = Spectrum12::from_rgb_and_nir({.52f, .44f, .315f}, .62f);
        silk.weathering_tint = {.4f, .33f, .23f};
        silk.roughness = .9f;
        down = lib.register_material(silk);

        // Tannins absorb blue strongly; suspended silt adds a faint brown glow.
        auto tea = lib.get(mat_id(B::ShallowWater));
        tea.name = "Tannic marsh water";
        tea.reflectance = Spectrum12::from_rgb_and_nir({.017f, .0145f, .0075f}, .004f);
        tea.transmittance = Spectrum12::from_rgb_and_nir({.115f, .062f, .013f}, .012f);
        tea.bump_strength = .011f;
        tea.bump_scale = 5;
        tea.roughness = .02f;
        water = lib.register_material(tea);
        auto ooze = lib.get(mat_id(B::DampSoil));
        ooze.name = "Organic marsh mud";
        ooze.reflectance = Spectrum12::from_rgb_and_nir({.047f, .036f, .023f}, .075f);
        ooze.weathering_tint = {.033f, .03f, .017f};
        ooze.bump_scale = 42;
        silt = lib.register_material(ooze);
        auto float_leaf = lib.get(strap);
        float_leaf.name = "Lemna fronds";
        float_leaf.reflectance = Spectrum12::from_rgb_and_nir(lerp({.112f, .195f, .028f}, {.17f, .15f, .04f}, autumn), .46f);
        float_leaf.roughness = .35f;
        lemna = lib.register_material(float_leaf);
    }

    int prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return int(id);
    }

    // Spongy, plano-convex blades emerge from a sheathing base, stiff at first
    // and then arching. Senescence always proceeds from the tip downward.
    void blade(Mesh& m, Seed key, Vec3 base, float heading, const Strap& s, MaterialId mat, bool dead) {
        Rng r(key);
        constexpr int rows = 30;
        Vec3 dir = radial(heading), across{-dir.y, dir.x, 0};
        Vec3 pos = base;
        float roll0 = r.range(-.25f, .25f), wave = r.uniform() * kTwoPi, sway = r.range(-.16f, .16f);
        float tint = r.range(-.6f, .6f);
        for (int i = 0; i <= rows; ++i) {
            float t = float(i) / rows;
            float bend = s.tilt + s.droop * t * t * (.45f + .55f * t) + s.kink * smoothstep(s.kink_at - .012f, s.kink_at + .03f, t);
            Vec3 lateral = normalize(dir + across * (sway * t));
            Vec3 tangent = lateral * std::sin(bend) + up * std::cos(bend);
            if (i) pos += tangent * (s.length / rows);
            Vec3 side0 = normalize(cross(tangent, cross(across, tangent)));
            Vec3 face0 = cross(side0, tangent);
            float roll = roll0 + s.twist * t * t + .1f * std::sin(9 * t + wave);
            Vec3 side = side0 * std::cos(roll) + face0 * std::sin(roll);
            Vec3 face = cross(side, tangent);
            float taper = smoothstep(-.12f, .1f, t) * std::pow(std::max(0.f, 1 - std::pow(t, 2.9f)), .75f);
            float w = .5f * s.width * taper + .0004f;
            float gutter = .34f * (1 - smoothstep(0, .5f, t)) + (dead ? .25f : .08f);
            for (int j = -2; j <= 2; ++j) {
                float u = j * .5f;
                float cup = gutter * u * u * w * 1.7f - (j == 0 ? .0011f * (1 - t) : 0);
                m.positions.push_back(pos + side * (u * w) + face * cup);
                m.uvs.push_back({.5f + .5f * u, dead ? .5f : t});
                SurfaceAttrs a;
                a.sky_exposure = .3f + .6f * t;
                a.height_above_ground = 1;
                a.color_jitter = clampf(tint + .24f * (j % 2) + .3f * gradient_noise({t * 14, u * 3, wave}), -1, 1);
                m.attrs.push_back(a);
                float streak = .06f * gradient_noise({u * 4.f, t * 5, wave * 3});
                float dried = dead ? 1 : smoothstep(1 - s.brown - .07f, 1 - s.brown + .05f, t + streak);
                float sheath = 1 - smoothstep(.05f, .24f, t);
                Vec3 rgb = lerp(leaf_green * (.92f + .22f * t), leaf_pale, .8f * sheath);
                float yellow = smoothstep(1 - s.brown - .15f, 1 - s.brown, t + streak);
                rgb = lerp(rgb, {.22f, .205f, .05f}, .65f * yellow);
                rgb = lerp(rgb, leaf_tan * (.8f + .35f * hash_float(uint32_t(key.value >> 7))), dried);
                m.vertex_albedo.push_back({rgb, lerpf(.475f, .43f, dried)});
                if (i && j > -2) {
                    uint32_t k = uint32_t(m.positions.size()) - 1;
                    m.indices.insert(m.indices.end(), {k - 6, k - 1, k, k - 6, k, k - 5});
                    m.face_materials.insert(m.face_materials.end(), {mat, mat});
                }
            }
        }
    }

    Mesh blades(const char* name, PartId part) {
        Mesh m;
        m.name = name;
        m.default_part = part;
        m.double_sided = true;
        return m;
    }

    // Leaves are distichous: two opposed ranks, so each ramet is a flat fan.
    void fan(Mesh& m, Seed key, int count, float size, float first_tilt) {
        Rng r(key);
        for (int i = 0; i < count; ++i) {
            float age = float(i) / std::max(1, count - 1); // 0 innermost
            Strap s;
            s.length = size * (1.0f - .3f * age * age) * r.range(.9f, 1.06f);
            s.width = r.range(.0145f, .0235f);
            s.tilt = first_tilt + .035f + .17f * age * r.range(.6f, 1.3f);
            s.droop = r.range(.2f, .62f);
            s.droop += .95f * age * r.uniform();
            s.twist = r.range(-2.6f, 2.6f);
            s.brown = .02f + .07f * r.uniform() + .16f * age * age * env.weathering;
            if (r.chance(.13f + .5f * env.wind_damage)) {
                s.kink_at = r.range(.5f, .85f);
                s.kink = r.range(.7f, 1.9f);
            }
            float heading = (i % 2) * kPi + r.range(-.3f, .3f);
            Vec3 foot = radial(heading) * (.004f + .009f * age);
            blade(m, key.child("leaf", i), foot, heading, s, strap, false);
        }
    }

    void lathe(Mesh& m, Vec3 base, Vec3 axis, const std::vector<Vec2>& profile, int sides, MaterialId mat, float rough, float phase) {
        Basis f = Basis::from_normal(axis);
        uint32_t start = uint32_t(m.positions.size());
        for (size_t i = 0; i < profile.size(); ++i)
            for (int j = 0; j < sides; ++j) {
                Vec3 d = radial(kTwoPi * j / sides);
                float bump = 1 + rough * gradient_noise({d.x * 2.2f + phase, d.y * 2.2f, profile[i].x * 45});
                m.positions.push_back(base + f.to_world(d) * (profile[i].y * bump) + axis * profile[i].x);
                m.uvs.push_back({float(j) / sides, profile[i].x});
                SurfaceAttrs a;
                a.sky_exposure = .7f;
                a.color_jitter = clampf(1.3f * gradient_noise({d.x * 3, d.y * 3 + phase, profile[i].x * 60}), -1, 1);
                m.attrs.push_back(a);
                if (i) {
                    uint32_t a0 = start + uint32_t(i - 1) * sides + j, b0 = start + uint32_t(i - 1) * sides + (j + 1) % sides;
                    m.indices.insert(m.indices.end(), {a0, b0, b0 + sides, a0, b0 + sides, a0 + sides});
                    m.face_materials.insert(m.face_materials.end(), {mat, mat});
                }
            }
    }

    void inflorescence(Prototype& p, Seed key, float top, bool old) {
        Rng r(key);
        auto culm = strands("Cattail culm", old ? dry : stalk, stalks, false);
        float bow = r.range(-.05f, .05f), arc = r.uniform() * kTwoPi;
        Vec3 side = radial(arc);
        Vec3 a = -up * .02f, b = up * (.5f * top) + side * bow, c = up * top + side * (bow * .25f + (old ? .09f : 0));
        culm.add_strand({a, a, lerp(a, b, .5f) + side * bow * .3f, b, c, c}, {.0074f, .0074f, .0066f, .0056f, .0043f, .0043f}, .1f);
        p.curves.push_back(std::move(culm));
        Vec3 axis = normalize(c - b + side * bow);
        float len = r.range(.125f, .185f), rad = r.range(.0112f, .0145f), phase = r.range(0, 20);
        Mesh m;
        m.name = "Seed spike";
        m.default_part = spikes;
        std::vector<Vec2> profile;
        constexpr int rings = 30;
        for (int i = 0; i <= rings; ++i) {
            float t = float(i) / rings;
            float cap = std::pow(std::max(0.f, 1 - std::pow(std::abs(2 * t - 1), 9.f)), .5f);
            float eaten = old ? 1 - .75f * smoothstep(.05f, .4f, gradient_noise({t * 6, phase, 1})) : 1;
            profile.push_back({t * len, .0028f + (rad - .0028f) * cap * eaten * (1 - .06f * t)});
        }
        Vec3 foot = c - axis * .004f;
        lathe(m, foot, axis, profile, 18, velvet, .045f, phase);
        // Broadleaf cattail carries its staminate spindle directly on top.
        float spike = r.range(.08f, .15f);
        std::vector<Vec2> tail;
        for (int i = 0; i <= 14; ++i) {
            float t = float(i) / 14;
            tail.push_back({t * spike, (.0027f + .0011f * std::sin(t * 9 + phase)) * (1 - t * t * .85f)});
        }
        lathe(m, foot + axis * (len - .002f), axis, tail, 8, spindle, .3f, phase);
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));

        // Packed stigmas give a soft halo; ripe spikes burst into tan down.
        auto nap = strands("Stigma nap", velvet, spikes, true);
        Basis f = Basis::from_normal(axis);
        for (int i = 0; i < 620; ++i) {
            Vec3 d = f.to_world(radial(i * divergence));
            float t = .03f + .94f * (i + r.uniform()) / 620;
            Vec3 q = foot + axis * (t * len) + d * (rad * .95f);
            float out_len = r.range(.0011f, .0024f);
            Vec3 e = q + d * out_len + r.unit_sphere() * .0005f;
            nap.add_strand({q, e}, {.00026f, .00012f}, r.range(-.8f, .8f));
        }
        if (!old) p.curves.push_back(std::move(nap));
        if (old) {
            auto cotton = strands("Loose seed down", down, fluff, true);
            for (int i = 0; i < 2600; ++i) {
                float t = r.uniform();
                float clump = gradient_noise({t * 6, phase, 1});
                if (clump < -.12f) continue;
                Vec3 d = f.to_world(radial(r.uniform() * kTwoPi));
                d = normalize(d + r.unit_sphere() * .55f);
                Vec3 q = foot + axis * (t * len) + d * (rad * .5f);
                float loft = r.range(.008f, .025f) * (.6f + clump), sag = r.range(0, .008f);
                Vec3 e = q + d * loft - up * sag;
                Vec3 mid = lerp(q, e, .5f) + r.unit_sphere() * .003f;
                cotton.add_strand({q, mid, e}, {.00022f, .0003f, .00012f}, r.range(-.6f, .8f));
            }
            p.curves.push_back(std::move(cotton));
        }
    }

    void ramets() {
        auto start = [&](int i, int& slot, Prototype p) {
            int id = prototype(std::move(p));
            if (!i) slot = id;
        };
        for (int i = 0; i < fan_variants; ++i) {
            Seed key = seed.child("fan", i);
            Rng r(key);
            Prototype p;
            p.name = "Vegetative cattail ramet " + std::to_string(i);
            Mesh m = blades("Strap leaves", leaves);
            int count = r.range_int(6, 10);
            fan(m, key, count, height * r.range(.88f, 1.1f), 0);
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            start(i, fans, std::move(p));
        }
        for (int i = 0; i < fertile_variants; ++i) {
            Seed key = seed.child("fertile", i);
            Rng r(key);
            Prototype p;
            p.name = "Fruiting cattail ramet " + std::to_string(i);
            Mesh m = blades("Strap leaves", leaves);
            int count = r.range_int(5, 7);
            fan(m, key, count, height * r.range(.86f, 1.04f), .02f);
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            bool ripe = i >= fertile_variants - 1 - int(4 * autumn);
            inflorescence(p, key.child("spike"), height * r.range(.93f, 1.12f), ripe);
            start(i, fertile, std::move(p));
        }
        for (int i = 0; i < dead_variants; ++i) {
            Seed key = seed.child("dead", i);
            Rng r(key);
            Prototype p;
            p.name = "Standing dead ramet " + std::to_string(i);
            Mesh m = blades("Bleached blades", straw);
            int count = r.range_int(3, 6);
            for (int j = 0; j < count; ++j) {
                Strap s;
                s.length = height * r.range(.5f, .85f);
                s.width = r.range(.009f, .016f);
                s.tilt = r.range(.05f, .4f);
                s.droop = r.range(.2f, .9f);
                s.kink_at = r.range(.22f, .7f);
                s.kink = r.range(.6f, 2.1f);
                s.twist = r.range(-5, 5);
                float heading = (j % 2) * kPi + r.range(-.7f, .7f);
                blade(m, key.child("leaf", j), {}, heading, s, dry, true);
            }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            if (i == 0 && autumn > .3f) inflorescence(p, key.child("spike"), height * .78f, true);
            start(i, deads, std::move(p));
        }
        for (int i = 0; i < straw_variants; ++i) {
            Seed key = seed.child("straw", i);
            Rng r(key);
            Prototype p;
            p.name = "Fallen blades " + std::to_string(i);
            Mesh m = blades("Matted straw", straw);
            for (int j = 0; j < 4; ++j) {
                Strap s;
                s.length = r.range(.3f, 1.05f);
                s.width = r.range(.008f, .017f);
                s.tilt = r.range(1.47f, 1.56f);
                s.droop = r.range(.0f, .07f);
                s.twist = r.range(-1.2f, 1.2f);
                float heading = r.range(-.5f, .5f);
                float ox = r.range(-.4f, .1f), oy = r.range(-.09f, .09f);
                blade(m, key.child("leaf", j), {ox, oy, .004f * j}, heading, s, dry, true);
            }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            start(i, straws, std::move(p));
        }
    }

    // Rounded-square radial coordinate; 1 at the nominal edge of the patch.
    float reach(Vec3 p) const {
        Vec3 q = p * (1 / half);
        float r = std::pow(std::pow(std::abs(q.x), 3.f) + std::pow(std::abs(q.y), 3.f), 1 / 3.f);
        return r + .075f * gradient_noise(p * 1.1f + Vec3{5, 2, 0}) + .03f * gradient_noise(p * 3.7f);
    }

    // The deepest corner stays open, too wet for rhizomes to colonise.
    float lead(Vec3 p) const {
        Vec3 q = p - Vec3{.2f, .7f, 0} * half;
        return 1 - smoothstep(.34f, .6f, length(Vec2{q.x / half * .75f, q.y / half}) + .16f * gradient_noise(p * 1.6f));
    }

    float floor(Vec3 p) const {
        float r = reach(p);
        float bank = smoothstep(.78f, 1.03f, r);
        float bed = -.27f + .11f * gradient_noise(p * 1.7f + Vec3{0, 9, 3}) + .05f * gradient_noise(p * 5.3f);
        float hummock = .23f * smoothstep(.15f, .5f, gradient_noise(p * 2.4f + Vec3{17, 3, 0}));
        float rim = .012f + .016f * gradient_noise(p * 4.1f);
        float detail = .011f * gradient_noise(p * 14) + .005f * gradient_noise(p * 37);
        float z = lerpf(lerpf(bed + hummock, -.31f, lead(p)), rim, bank) + detail;
        return lerpf(z, -.16f, smoothstep(1.12f, 1.42f, r));
    }

    // Stands are clonal: dense cores, a ragged edge and a lead of open water.
    float stand(Vec3 p) const {
        float edge = 1 - smoothstep(.88f, 1.02f, reach(p));
        float clone = .74f + .75f * gradient_noise(p * 1.25f + Vec3{3, 8, 1});
        return saturate(edge * clone * (1 - lead(p)));
    }

    void plant() {
        auto points = geom_ops::poisson_disk(seed.child("rhizome"), {-half, -half}, {half, half}, .135f / std::sqrt(density));
        for (size_t i = 0; i < points.size(); ++i) {
            Rng r(seed.child("ramet", i));
            Vec3 p{points[i].x, points[i].y, 0};
            if (!r.chance(stand(p) * (1 - .45f * env.burn_severity))) continue;
            p.z = floor(p) - .03f;
            InstanceState s;
            s.instance_id = uint32_t(i + 1);
            float bright = r.range(.8f, 1.16f), yellow = r.range(-.08f, .16f);
            s.tint_scale = Vec3{bright * (1 + yellow), bright, bright * (1 - yellow)};
            float azimuth = r.uniform() * kTwoPi, tip = std::abs(r.normal(0, .06f));
            Vec3 lean = normalize(up + radial(azimuth) * tip + Vec3{.8f, .3f, 0} * (.05f + .5f * env.wind_damage));
            float roll = r.uniform() * kTwoPi;
            float shore = .8f + .2f * smoothstep(1.f, .7f, reach(p));
            float size = shore * r.range(.8f, 1.1f);
            float kind = r.uniform();
            int id = kind < .17f + .14f * autumn ? deads + r.range_int(0, dead_variants - 1)
                   : kind < .47f ? fertile + r.range_int(0, fertile_variants - 1)
                                 : fans + r.range_int(0, fan_variants - 1);
            out.instances[id].add(orient(p, lean, roll, size), s);
        }
        int fallen = int(half * half * 4 * 13);
        for (int i = 0; i < fallen; ++i) {
            Rng r(seed.child("mat", i));
            float x = r.range(-1.02f, 1.02f), y = r.range(-1.02f, 1.02f);
            Vec3 p{x * half, y * half, 0};
            if (!r.chance(.035f + stand(p))) continue;
            p.z = std::max(floor(p), water_level) + r.range(.002f, .02f);
            float roll = r.uniform() * kTwoPi, tone = r.range(.45f, 1.1f), tilt = r.range(-.03f, .12f);
            float az = r.uniform() * kTwoPi, size = r.range(.7f, 1.2f);
            InstanceState s;
            s.tint_scale = Vec3{tone, tone * .97f, tone * .92f};
            out.instances[straws + r.range_int(0, straw_variants - 1)].add(orient(p, normalize(up + radial(az) * tilt), roll, size), s);
        }
    }

    void duckweed() {
        for (int i = 0; i < weed_variants; ++i) {
            Mesh m;
            m.name = "Lemna raft";
            m.default_material = lemna;
            m.default_part = weed;
            m.double_sided = true;
            for (int j = 0; j < 130; ++j) {
                Rng r(seed.child("lemna", i).child(j));
                Vec2 d = r.disk();
                Vec3 c{d.x * .062f, d.y * .062f, .0006f};
                float yaw = r.uniform() * kTwoPi, tint = r.range(-1, 1), size = r.range(.0016f, .0029f);
                Vec3 x = radial(yaw) * size, y = radial(yaw + kHalfPi) * (size * .7f);
                uint32_t base = uint32_t(m.positions.size());
                for (int k = 0; k < 7; ++k) {
                    Vec3 e = k ? x * std::cos(k * kPi / 3) + y * std::sin(k * kPi / 3) : Vec3{0, 0, .0004f};
                    m.positions.push_back(c + e);
                    m.attrs.push_back({.color_jitter = tint});
                    if (k) m.indices.insert(m.indices.end(), {base, base + k, base + k % 6 + 1});
                }
            }
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = "Duckweed raft " + std::to_string(i);
            p.meshes.push_back(std::move(m));
            int id = prototype(std::move(p));
            if (!i) fronds = id;
        }
        auto points = geom_ops::poisson_disk(seed.child("rafts"), {-half * 1.05f, -half * 1.05f}, {half * 1.05f, half * 1.05f}, .062f);
        float bloom = .3f - .22f * autumn;
        for (size_t i = 0; i < points.size(); ++i) {
            Rng r(seed.child("raft", i));
            Vec3 p{points[i].x, points[i].y, water_level + .0008f};
            // Wind packs rafts into the lee of the stems and along the bank.
            float drift = gradient_noise(p * 1.5f + Vec3{2, 6, 4}) + .5f * gradient_noise(p * 4.4f) + .25f * smoothstep(.7f, 1.f, reach(p));
            if (floor(p) > water_level - .004f || !r.chance(smoothstep(.34f, .62f, drift + bloom * .4f))) continue;
            float yaw = r.uniform() * kTwoPi, size = r.range(.75f, 1.15f);
            out.instances[fronds + r.range_int(0, weed_variants - 1)].add(orient(p, up, yaw, size));
        }
    }

    void bank() {
        for (int i = 0; i < sedge_variants; ++i) {
            auto live = strands("Sedge blades", sedge, sedges, true);
            auto old = strands("Cured sedge", dry, sedges, true);
            Seed key = seed.child("sedge", i);
            for (int j = 0; j < 85; ++j) {
                Rng r(key.child("blade", j));
                Vec2 d = r.disk();
                Vec3 base{d.x * .055f, d.y * .055f, -.03f};
                Vec3 dir = normalize(Vec3{d.x, d.y, 0} + r.unit_sphere() * .4f);
                dir.z = 0;
                float len = r.range(.16f, .42f), splay = r.range(.15f, .8f), sag = r.range(.0f, .5f);
                float w = r.range(.0014f, .0029f), tint = r.range(-.9f, .9f);
                auto& set = r.chance(.24f + .4f * autumn) ? old : live;
                std::vector<Vec3> path;
                std::vector<float> widths;
                for (int k = 0; k <= 5; ++k) {
                    float t = k / 5.f;
                    path.push_back(base + up * (len * (t - sag * t * t * t)) + dir * (len * splay * t * t));
                    widths.push_back(w * (k == 5 ? .08f : 1 - .5f * t * t));
                }
                set.add_strand(path, widths, tint);
            }
            Prototype p;
            p.name = "Sedge tuft " + std::to_string(i);
            p.curves.push_back(std::move(live));
            p.curves.push_back(std::move(old));
            int id = prototype(std::move(p));
            if (!i) tufts = id;
        }
        float span = half * 1.3f;
        auto points = geom_ops::poisson_disk(seed.child("tussocks"), {-span, -span}, {span, span}, .095f);
        for (size_t i = 0; i < points.size(); ++i) {
            Rng r(seed.child("tussock", i));
            Vec3 p{points[i].x, points[i].y, 0};
            float d = reach(p);
            float ring = smoothstep(.94f, 1.02f, d) * (1 - smoothstep(1.1f, 1.26f, d));
            float z = floor(p);
            if (z < water_level + .015f || !r.chance(ring * (.56f + 1.1f * gradient_noise(p * 1.9f)))) continue;
            p.z = std::max(z, 0.f);
            InstanceState s;
            float tone = r.range(.75f, 1.15f);
            s.tint_scale = Vec3{tone, tone, tone * .9f};
            float roll = r.uniform() * kTwoPi, size = r.range(.55f, 1.15f);
            out.instances[tufts + r.range_int(0, sedge_variants - 1)].add(orient(p, up, roll, size), s);
        }
    }

    void ground() {
        Mesh m;
        m.name = "Marsh bed";
        m.default_material = silt;
        m.default_part = mud;
        float span = half * 1.36f;
        int n = int(2 * span / .034f);
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p{span * (2.f * i / n - 1), span * (2.f * j / n - 1), 0};
                p.z = floor(p);
                m.positions.push_back(p);
                SurfaceAttrs a;
                a.height_above_ground = 0;
                a.moisture = .7f * (1 - smoothstep(.0f, .04f, p.z - water_level));
                a.color_jitter = clampf(1.6f * gradient_noise(p * 8), -1, 1);
                m.attrs.push_back(a);
                if (i && j) {
                    uint32_t k = uint32_t(m.positions.size()) - 1, w = uint32_t(n) + 1;
                    m.indices.insert(m.indices.end(), {k - w - 1, k - w, k, k - w - 1, k, k - 1});
                }
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        // Trim the sheet to cells that touch water so it never undercuts the
        // graded bank or shows past the end of the mud.
        Mesh sheet;
        sheet.name = "Water surface";
        sheet.default_material = water;
        sheet.default_part = pool;
        constexpr int cells = 96;
        for (int j = 0; j <= cells; ++j)
            for (int i = 0; i <= cells; ++i) {
                sheet.positions.push_back({span * (2.f * i / cells - 1), span * (2.f * j / cells - 1), water_level});
                sheet.normals.push_back(up);
                sheet.attrs.push_back({});
            }
        for (int j = 0; j < cells; ++j)
            for (int i = 0; i < cells; ++i) {
                uint32_t a = uint32_t(j) * (cells + 1) + i, d = a + cells + 1;
                bool wet = false;
                for (uint32_t k : {a, a + 1, d, d + 1}) {
                    Vec3 p = sheet.positions[k];
                    wet |= floor(p) < water_level && reach(p) < 1.12f;
                }
                if (wet) sheet.indices.insert(sheet.indices.end(), {a, a + 1, d + 1, a, d + 1, d});
            }
        out.meshes.push_back(std::move(sheet));
    }

    void grow() {
        auto& h = out.terrain_hint;
        h.preferred_target_z = height * .46f;
        h.preferred_camera_dist = 7.5f;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::DampSoil);
        h.accent_material = mat_id(B::DampSoil);
        h.accent_radius = 5;
        h.grass_density = 30;
        CutoutVolume basin;
        basin.kind = CutoutVolume::Kind::ChannelTrough;
        basin.half_extents = {half * .72f, half * .72f, 1};
        basin.target_z = -.55f;
        basin.blend_width = half * .3f;
        basin.surface_material = mat_id(B::DampSoil);
        out.cutouts.push_back(basin);

        ramets();
        plant();
        duckweed();
        bank();
        ground();
        out.estimated_mass_kg = 11.5 * half * half * 4;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "cattail_reed_bed";
    out.category = "vegetation.wetland";
    Marsh(out, env, seed, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("cattail_reed_bed", "vegetation.wetland", "Broadleaf cattail marsh stand in shallow water (Typha latifolia)", generate)
