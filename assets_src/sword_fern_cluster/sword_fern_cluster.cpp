#include "../broadleaf_sapling_juvenile/plant_kit.hpp"

namespace {
using namespace sierra;
using namespace sierra::plantkit;

constexpr int green_forms = 7, dead_forms = 2;

// Two or three rosettes of arching evergreen fronds. Whole fronds are the prototypes, so a rosette costs
// one instance per frond.
struct Ferns {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId frond_part = out.register_part("Green fronds", "vegetation.fern");
    PartId stipe_part = out.register_part("Stipes and rachises", "vegetation.fern");
    PartId dead_part = out.register_part("Collapsed old fronds", "vegetation.fern");
    std::array<MaterialId, 3> greens;
    MaterialId tender, rust, rachis, chaff;
    float height, vigor;
    int crowns;
    uint32_t first = 0, first_dead = 0;

    Ferns(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env) : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(.68f, .88f) * (.65f + .5f * env.age)), .15f, 1.4f);
        crowns = int(clampf(params.get_float("crowns", float(r.range_int(2, 3))), 1, 5));
        vigor = clampf(params.get_float("density", 1), .3f, 1.6f);
        auto& lib = out.custom_materials;
        for (int i = 0; i < 3; ++i) {
            float tone = .84f + .16f * i;
            Vec3 c = Vec3{.034f + .005f * i, .076f, .019f} * tone;
            greens[size_t(i)] = leaf_material(lib, "Sword fern pinna " + std::to_string(i), c, .47f, c * Vec3{.9f, 1.25f, .45f}, .08f, .52f);
        }
        tender = leaf_material(lib, "Unfurling frond", {.098f, .175f, .032f}, .5f, {.09f, .20f, .02f}, .04f, .6f);
        rust = leaf_material(lib, "Dead frond", {.150f, .080f, .036f}, .34f, {.06f, .028f, .01f}, 0, .85f);
        rachis = wood_material(lib, B::WeatheredTimber, "Fern rachis", {.125f, .118f, .042f}, .42f, .55f, .08f, 90);
        chaff = leaf_material(lib, "Fern chaff", {.20f, .095f, .036f}, .38f, {.09f, .035f, .01f}, 0, .85f);
    }

    // A unit frond in the XZ plane: it leaves the origin along +X at `lift` and arches over.
    Prototype frond(Seed key, float lift, float sag, MaterialId mat, bool dead) {
        Rng r(key);
        constexpr int steps = 18;
        Path rib;
        Vec3 at;
        float sweep = r.range(-.23f, .23f);
        float twist = r.range(-.72f, .72f);
        sag *= r.range(.87f, 1.13f);
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps, angle = lift - sag * (.3f * t + .7f * t * t);
            rib.points.push_back(at);
            rib.radii.push_back(.0042f * std::pow(1.03f - t, .7f));
            at += (Vec3{std::cos(angle), sweep * t, 0} + up * std::sin(angle)) * (1.f / steps);
        }
        Prototype p;
        p.name = dead ? "Collapsed frond" : "Sword fern frond";
        auto stem = strands("Rachis", dead ? rust : rachis, dead ? dead_part : stipe_part);
        stem.add_strand(rib.points, rib.radii);
        Mesh m;
        m.name = "Pinnae";
        m.default_material = mat;
        m.default_part = dead ? dead_part : frond_part;
        m.double_sided = true;
        int pairs = r.range_int(38, 44);
        float torn = r.chance(.10f + .5f * env.wind_damage) ? r.range(.6f, .92f) : 2;
        for (int i = 0; i < 2 * pairs; ++i) {
            float u = (i / 2 + .5f * (i % 2) + r.range(-.12f, .12f)) / pairs, hand = i % 2 ? 1.f : -1.f;
            if (u > torn || r.chance(dead ? .3f : .02f)) continue;
            float t = .13f + .87f * saturate(u);
            float outline = lerpf(.55f, 1, smoothstep(0, .25f, u)) * std::pow(std::max(0.f, 1 - std::pow(std::max(0.f, u), 2.4f)), .8f);
            float len = .128f * outline * r.range(.92f, 1.08f);
            if (len < .006f) continue;
            Vec3 d = rib.direction(t), side = normalize(cross(up + Vec3{1e-3f, 0, 0}, d)) * hand, top = cross(d, side * hand);
            float vee = dead ? r.range(-.9f, .2f) : .17f + r.range(-.15f, .17f);
            vee += hand * twist * t;
            Vec3 aim = normalize(side + d * (.12f + .5f * u * u + r.range(-.06f, .06f)) + top * vee);
            Vec3 face = normalize(top + d * .22f - side * vee);
            pinna(m, r, rib.at(t), aim, face, d, len, dead ? rust : mat);
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        if (!dead) {
            auto scales = strands("Basal chaff", chaff, stipe_part, Type::FlatLinear);
            for (int i = 0; i < 46; ++i) {
                float t = .20f * std::pow(r.uniform(), 1.6f);
                Vec3 q = rib.at(t), e = normalize(r.unit_sphere() + rib.direction(t) * .8f);
                float l = r.range(.008f, .020f);
                scales.add_strand({q, q + e * (.6f * l), q + e * l}, {.0010f, .0013f, .0001f}, r.range(-.8f, .8f));
            }
            p.curves.push_back(std::move(scales));
        }
        p.curves.push_back(std::move(stem));
        return p;
    }

    // Toothed blade with the thumb-like lobe that marks sword fern, on the side toward the frond's tip.
    void pinna(Mesh& m, Rng& r, Vec3 foot, Vec3 axis, Vec3 face, Vec3 tipward, float len, MaterialId mat) {
        constexpr int rows = 16;
        float tooth = r.range(.12f, .24f);
        Vec3 side = normalize(cross(face, axis)), top = cross(axis, side);
        float ahead = dot(side, tipward) > 0 ? 1.f : -1.f, droop = r.range(.02f, .22f), sickle = r.range(.03f, .12f) * ahead;
        float tint = r.range(-.35f, .35f), half = r.range(.072f, .088f);
        uint32_t mid = 0, a = 0, b = 0;
        for (int i = 0; i < rows; ++i) {
            float t = float(i) / (rows - 1);
            float w = half * (i ? 1.03f - std::pow(t, 1.8f) : .36f);
            if (i && !(i & 1)) w *= 1 - tooth;
            auto put = [&](float x, float y, float light) {
                m.positions.push_back(foot + axis * (x * len) + side * ((y + sickle * x * x) * len) + top * ((-droop * x * x - .5f * std::abs(y)) * len));
                SurfaceAttrs s;
                s.color_jitter = clampf(tint + light, -1, 1);
                s.ao = .9f;
                m.attrs.push_back(s);
                return uint32_t(m.positions.size() - 1);
            };
            float lobe = i == 1 ? 1.75f : 1.f;
            uint32_t c = put(t, 0, .4f), p = put(t + (i == 1 ? .03f : .02f), w * (ahead > 0 ? lobe : 1), -.1f);
            uint32_t q = put(t + (i == 1 ? .03f : .02f), -w * (ahead < 0 ? lobe : 1), -.1f);
            if (i) {
                m.indices.insert(m.indices.end(), {mid, c, p, mid, p, a, mid, q, c, mid, b, q});
                m.face_materials.insert(m.face_materials.end(), 4, mat);
            }
            mid = c;
            a = p;
            b = q;
        }
    }

    void rosette(int index) {
        Seed key = seed.child("rosette", index);
        Rng r(key);
        float size = index ? r.range(.55f, .88f) : 1, len = 1.28f * height * size;
        Vec3 heart{};
        if (index) {
            float bearing = index * 2.2f + r.uniform();
            heart = radial(bearing) * (height * r.range(.5f, .85f));
        }
        int fronds = int(r.range(24, 34) * vigor * (.55f + .5f * size));
        for (int i = 0; i < fronds; ++i) {
            Rng f(key.child("frond", i));
            if (f.chance(.9f * env.burn_severity)) continue;
            float rank = (i + .5f) / fronds, bearing = i * golden + f.range(-.35f, .35f);
            // Forms run from the steep young centre to the reclining outer whorl.
            int form = std::clamp(int(rank * green_forms + f.range(-.9f, .9f)), 0, green_forms - 1);
            Vec3 dir = radial(bearing), foot = heart + dir * (.05f * size * height) - up * .02f;
            float scale = len * f.range(.80f, 1.12f), roll = f.range(-.35f, .35f);
            InstanceState s = leaf_light(f, .45f + .5f * (1 - rank) + .15f * f.uniform());
            out.instances[first + uint32_t(form)].add(Mat4::translation(foot) * Mat4::rotation_z(bearing) * Mat4::rotation_x(roll) * Mat4::scale(scale), s);
        }
        int old = int(4 + 7 * env.age);
        for (int i = 0; i < old; ++i) {
            Rng f(key.child("old", i));
            float bearing = i * golden + 1.1f, scale = len * f.range(.7f, .95f), roll = f.range(-.8f, .8f);
            Vec3 foot = heart + radial(bearing) * (.04f * height);
            InstanceState s = leaf_light(f, f.uniform());
            out.instances[first_dead + uint32_t(i % dead_forms)].add(Mat4::translation(foot) * Mat4::rotation_z(bearing) * Mat4::rotation_x(roll) * Mat4::scale(scale), s);
        }
        crozier(r, heart, size);
        // The scaly rootstock reaches below grade so that the crown stays seated on a slope.
        RockOptions o{.subdivisions = 3, .fracture_planes = 0, .fracture_strength = 0, .ridge_strength = .30f, .micro_roughness = .14f,
                      .flatten_bottom = 0, .material = rust, .part = dead_part};
        auto m = geom_ops::make_displaced_rock(key.child("stock"), Vec3{.11f, .11f, .17f} * (size * height), o);
        Mesh stock;
        stock.default_material = rust;
        stock.default_part = dead_part;
        geom_ops::append_mesh(stock, m, Mat4::translation(heart - up * .10f));
        out.meshes.push_back(std::move(stock));
    }

    void crozier(Rng& r, Vec3 heart, float size) {
        float spring = std::exp(-60 * (env.season - .3f) * (env.season - .3f));
        auto coil = strands("Croziers", tender, frond_part);
        for (int i = 0; i < 1 + int(7 * spring); ++i) {
            Vec3 dir = radial(i * golden + 1), foot = heart + dir * .02f;
            float tall = height * size * r.range(.18f, .42f), turn = r.range(.012f, .020f);
            std::vector<Vec3> p{foot - up * .03f, foot + up * (.5f * tall), foot + up * tall + dir * (.08f * tall)};
            std::vector<float> w{.004f, .0036f, .0032f};
            Vec3 top = p.back();
            for (int k = 1; k <= 18; ++k) {
                float a = k * .5f, rad = turn * std::exp(-.12f * a);
                p.push_back(top + dir * (turn - rad * std::cos(a)) + up * (rad * std::sin(a)));
                w.push_back(.0030f * std::exp(-.05f * a));
            }
            coil.add_strand(p, w);
        }
        out.curves.push_back(std::move(coil));
    }

    void grow() {
        for (int i = 0; i < green_forms; ++i) {
            Rng r(seed.child("form", i));
            float rank = (i + .5f) / green_forms, lift = lerpf(1.36f, .72f, rank) + r.range(-.08f, .08f), sag = lerpf(1.0f, 1.5f, rank) + r.range(-.2f, .25f);
            sag += .7f * env.snow_load;
            uint32_t id = add_group(out, frond(seed.child("frond", i), lift, sag, greens[size_t(i % 3)], false));
            if (!i) first = id;
        }
        for (int i = 0; i < dead_forms; ++i) {
            uint32_t id = add_group(out, frond(seed.child("dead", i), .42f - .25f * i, 1.05f, rust, true));
            if (!i) first_dead = id;
        }
        for (int i = 0; i < crowns; ++i) rosette(i);
        forest_hint(out, height, 2 * height);
        out.estimated_mass_kg = 3.5f * crowns * height * height;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "sword_fern_cluster";
    out.category = "vegetation.understory";
    Ferns(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("sword_fern_cluster", "vegetation.understory", "Arching woodland sword fern rosettes without a ground plate", generate)
