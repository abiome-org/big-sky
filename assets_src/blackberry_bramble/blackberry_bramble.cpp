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
constexpr int palmate_variants = 9;  // five leaflets, first-year canes
constexpr int trifoliate_variants = 7;
constexpr int withered_variants = 4;
constexpr int truss_variants = 7;
constexpr int litter_variants = 4;
constexpr int herb_variants = 5;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

Mat4 frame_at(Vec3 base, Vec3 axis, Vec3 face, float scale) {
    // Local +X follows the petiole and local +Z is the upper leaf surface.
    Vec3 y = normalize(cross(face, axis));
    Vec3 z = cross(axis, y);
    return Mat4::from_basis(axis * scale, y * scale, z * scale, base);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, bool flat) {
    CurveSet c;
    c.name = name;
    c.material = mat;
    c.part = part;
    c.type = flat ? CurveSet::CurveType::FlatLinear : CurveSet::CurveType::RoundBSpline;
    return c;
}

// CurveSet pads each endpoint once. Repeat it here too so a uniform cubic
// B-spline passes through the attachment points exactly.
void shoot(CurveSet& c, Vec3 a, Vec3 mid, Vec3 b, float width, float tip, float tint = 0) {
    c.add_strand({a, a, mid, b, b}, {width, width, (width + tip) * .5f, tip, tip}, tint);
}

struct Bramble {
    AssetGeometry& out;
    const EnvState& env;
    Seed seed;
    PartId canes = out.register_part("Arching live canes", "shrub.branch");
    PartId thorns = out.register_part("Hooked prickles", "shrub.thorn");
    PartId dead = out.register_part("Dried floricanes", "shrub.deadwood");
    PartId leaves = out.register_part("Compound leaves", "shrub.foliage");
    PartId fruit = out.register_part("Berry trusses", "shrub.fruit");
    PartId litter = out.register_part("Leaf litter", "ground.litter");
    PartId herbs = out.register_part("Rank grass margin", "ground.grass");
    PartId soil = out.register_part("Shaded soil", "ground.soil");
    std::array<MaterialId, 4> laminae;
    MaterialId rib, wither, cane, cane_green, prickle, husk, black, red, green, calyx, duff, grass;
    Vec3 half;
    float height, density, autumn, bare;
    int palmate = 0, trifoliate = 0, withered = 0, trusses = 0, fallen = 0, tufts = 0;

    Bramble(AssetGeometry& out, const EnvState& env, Seed seed, const AssetParams& params)
        : out(out), env(env), seed(seed) {
        float vigour = .72f + .43f * env.age;
        half.x = .5f * clampf(params.get_float("length", 3.5f * vigour), 1, 10);
        half.y = .5f * clampf(params.get_float("width", 2.5f * vigour), 1, 8);
        height = clampf(params.get_float("height", 1.6f * vigour), .5f, 3.2f);
        density = clampf(params.get_float("density", 1), .2f, 1.7f);
        autumn = smoothstep(.68f, .9f, env.season);
        // Himalayan blackberry is semi-evergreen: about half the leaves hang
        // on through winter in mild climates.
        bare = .55f * (1 - smoothstep(.05f, .22f, env.season)) + .3f * smoothstep(.86f, 1, env.season);
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        for (int i = 0; i < int(laminae.size()); ++i) {
            auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
            leaf.name = "Rubus lamina " + std::to_string(i);
            float tone = .84f + .13f * i;
            Vec3 summer = Vec3{.047f, .089f, .024f} * tone;
            Vec3 turned = i % 2 ? Vec3{.21f, .062f, .022f} : Vec3{.25f, .17f, .035f};
            float shift = autumn * (.25f + .22f * i);
            leaf.reflectance = Spectrum12::from_rgb_and_nir(lerp(summer, turned, shift), .485f);
            leaf.transmittance = Spectrum12::from_rgb_and_nir(lerp(Vec3{.042f, .102f, .010f} * tone, turned * .7f, shift), .38f);
            leaf.weathering_tint = {.075f, .088f, .032f};
            leaf.roughness = .47f;
            leaf.coat_weight = .2f;
            leaf.coat_roughness = .33f;
            leaf.bump_scale = 190;
            leaf.bump_strength = .06f;
            laminae[i] = lib.register_material(leaf);
        }
        auto vein = lib.get(laminae[3]);
        vein.name = "Petioles and midribs";
        vein.reflectance = Spectrum12::from_rgb_and_nir({.185f, .175f, .072f}, .5f);
        vein.weathering_tint = {.16f, .12f, .06f};
        rib = lib.register_material(vein);
        auto brown = lib.get(mat_id(B::PonderosaNeedleDry));
        brown.name = "Withered bramble leaf";
        brown.reflectance = Spectrum12::from_rgb_and_nir({.17f, .098f, .046f}, .35f);
        brown.transmittance = Spectrum12::from_rgb_and_nir({.05f, .025f, .01f}, .2f);
        brown.weathering_tint = {.1f, .07f, .042f};
        wither = lib.register_material(brown);
        auto herb = lib.get(mat_id(B::LiveGrass));
        herb.name = "Rank meadow grass";
        herb.reflectance = Spectrum12::from_rgb_and_nir({.078f, .132f, .034f}, .5f);
        grass = lib.register_material(herb);

        auto solid = [&](const char* name, Vec3 rgb, float nir, float rough, float coat, float scale, float bump, MicroDetailType d) {
            auto m = lib.get(mat_id(B::WeatheredTimber));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.weathering_tint = rgb * .7f;
            m.roughness = rough;
            m.coat_weight = coat;
            m.coat_roughness = .2f;
            m.bump_scale = scale;
            m.bump_strength = bump;
            m.micro_detail = d;
            return lib.register_material(m);
        };
        cane = solid("Sun-reddened cane", {.128f, .033f, .036f}, .38f, .42f, .2f, 45, .07f, MicroDetailType::WoodGrain);
        cane_green = solid("Shaded cane", {.108f, .115f, .042f}, .42f, .45f, .16f, 45, .07f, MicroDetailType::WoodGrain);
        prickle = solid("Prickles", {.27f, .115f, .075f}, .4f, .4f, .2f, 0, 0, MicroDetailType::None);
        husk = solid("Spent grey canes", {.235f, .18f, .125f}, .37f, .88f, 0, 60, .35f, MicroDetailType::BarkFissure);
        black = solid("Ripe drupelets", {.0105f, .0055f, .0105f}, .12f, .19f, .6f, 0, 0, MicroDetailType::None);
        red = solid("Reddening drupelets", {.27f, .018f, .016f}, .45f, .24f, .45f, 0, 0, MicroDetailType::None);
        green = solid("Hard green drupelets", {.15f, .185f, .055f}, .48f, .35f, .3f, 0, 0, MicroDetailType::None);
        calyx = solid("Felted sepals", {.24f, .255f, .16f}, .5f, .9f, 0, 300, .2f, MicroDetailType::LimeMortar);
        auto floor = lib.get(mat_id(B::PineDuffLitter));
        floor.name = "Bramble leaf mould";
        floor.reflectance = Spectrum12::from_rgb_and_nir({.062f, .041f, .024f}, .14f);
        floor.weathering_tint = {.04f, .03f, .019f};
        duff = lib.register_material(floor);
    }

    int prototype(Prototype p, int variant, int& first) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        if (!variant) first = int(id);
        return int(id);
    }

    // Broad ovate leaflet with doubly serrate margins. Lateral veins press
    // the blade into shallow pleats, which break up its specular reflection.
    void leaflet(Mesh& m, CurveSet* veins, Seed key, Vec3 base, Vec3 axis, Vec3 normal, float len, MaterialId mat, float curl) {
        Rng r(key);
        Vec3 side = normalize(cross(normal, axis));
        normal = cross(axis, side);
        float width = len * r.range(.31f, .375f);
        float fold = r.range(.10f, .34f) + curl, arch = -r.range(.06f, .3f) - curl;
        float tint = r.range(-.55f, .55f), twist = r.range(-.25f, .25f) + curl * .8f, wave = r.uniform() * kTwoPi;
        constexpr int rows = 18, cols = 6;
        uint32_t start = uint32_t(m.positions.size());
        for (int i = 0; i <= rows; ++i) {
            float t = float(i) / rows;
            float span = std::pow(std::max(.0006f, std::sin(kPi * std::pow(t, .74f))), .8f) * (1 - .3f * smoothstep(.6f, 1, t));
            for (int j = 0; j <= cols; ++j) {
                float u = 2.f * j / cols - 1, v = std::abs(u);
                float tooth = v > .9f ? (i % 2 ? .13f : -.05f) + (i % 4 == 1 ? .07f : 0) : 0;
                float y = u * span * width * (1 + tooth);
                float x = t + v * .055f * span + (v > .9f && i % 2 ? .018f : 0);
                float pleat = .021f * std::sin((t - .28f * v) * rows * kPi * .5f) * v * (1.3f - v);
                float z = fold * v * span * .36f + arch * t * t + twist * u * (t - .3f) * .3f + pleat + .014f * std::sin(5 * t + wave) * v;
                m.positions.push_back(base + axis * (x * len) + side * y + normal * (z * len));
                m.uvs.push_back({.5f + .5f * u, .2f + .55f * t});
                SurfaceAttrs a;
                a.sky_exposure = .7f;
                a.color_jitter = clampf(tint + (j == cols / 2 ? .5f : 0) + pleat * 11 + .12f * v, -1, 1);
                m.attrs.push_back(a);
                if (i && j) {
                    uint32_t k = uint32_t(m.positions.size()) - 1, w = cols + 1;
                    m.indices.insert(m.indices.end(), {k - w - 1, k, k - w, k - w - 1, k - 1, k});
                    m.face_materials.insert(m.face_materials.end(), {mat, mat});
                }
            }
        }
        if (veins) {
            auto at = [&](int i) { return m.positions[start + uint32_t(i) * (cols + 1) + cols / 2] - normal * .0002f; };
            veins->add_strand({at(0), at(6), at(12), at(rows)}, {.0007f, .0005f, .0003f, .0001f}, tint);
        }
    }

    void compound(int variant, int count, bool withering) {
        Prototype p;
        Seed key = seed.child(withering ? "withered" : count == 5 ? "palmate" : "trifoliate", variant);
        Rng r(key);
        p.name = std::string(withering ? "Withered" : count == 5 ? "Palmate" : "Trifoliate") + " leaf " + std::to_string(variant);
        Mesh m;
        m.name = "Serrate leaflets";
        m.default_part = leaves;
        m.double_sided = true;
        auto stalk = strands("Petiolules", withering ? husk : rib, leaves, false);
        auto vein = strands("Midribs", withering ? husk : rib, leaves, true);
        auto hooks = strands("Petiole prickles", prickle, thorns, true);
        float reach = r.range(.045f, .075f), sag = r.range(-.012f, .012f);
        Vec3 hub{reach, 0, sag + .008f};
        shoot(stalk, {}, Vec3{reach * .5f, 0, .009f}, hub, .0013f, .001f);
        for (int i = 0; i < 6; ++i) {
            float t = .15f + .14f * i, a = r.uniform() * kTwoPi;
            Vec3 q{reach * t, 0, .008f * std::sin(t * 3)};
            Vec3 d{-.0012f, .0021f * std::cos(a), .0021f * std::sin(a)};
            hooks.add_strand({q, q + d}, {.0005f, .00006f});
        }
        float droop = withering ? r.range(.6f, 1.3f) : r.range(.0f, .4f);
        for (int i = 0; i < count; ++i) {
            Seed bud = key.child("leaflet", i);
            Rng q(bud);
            int rank = (i + 1) / 2;
            float hand = i % 2 ? 1.f : -1.f;
            float angle = i ? hand * (count == 5 ? (rank == 1 ? .98f : 1.98f) : 1.2f) + q.range(-.13f, .13f) : q.range(-.1f, .1f);
            float len = (i ? (rank == 1 ? .068f : .052f) : .083f) * q.range(.87f, 1.12f);
            float stem = i ? (rank == 1 ? .012f : .004f) : .024f;
            Vec3 axis = normalize(radial(angle) - up * (droop + q.range(-.12f, .22f)));
            Vec3 foot = hub + axis * stem;
            shoot(stalk, hub, lerp(hub, foot, .5f), foot, .0009f, .0007f);
            Vec3 normal = normalize(up + q.unit_sphere() * (withering ? .7f : .26f));
            int tone = std::clamp(variant % 4 + q.range_int(-1, 1), 0, 3);
            leaflet(m, &vein, bud, foot, axis, normal, len, withering ? wither : laminae[tone], withering ? q.range(.25f, .7f) : 0);
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(stalk));
        p.curves.push_back(std::move(vein));
        p.curves.push_back(std::move(hooks));
        prototype(std::move(p), variant, withering ? withered : count == 5 ? palmate : trifoliate);
    }

    // Each aggregate berry is a packed shell of separate drupelets.
    void berry(Mesh& m, Seed key, Vec3 top, Vec3 axis, float size, int stage) {
        Rng r(key);
        Basis f = Basis::from_normal(axis);
        MaterialId skin = stage == 0 ? green : stage == 1 ? red : black;
        int count = 34;
        for (int i = 0; i < count; ++i) {
            float t = (i + .5f) / count, z = 1 - 2 * t;
            Vec3 d = f.to_world(radial(i * divergence) * std::sqrt(1 - z * z) + up * z);
            Vec3 c = top + axis * (size * .95f) + (d + axis * (dot(d, axis) * .24f)) * (size * .68f);
            float rad = size * r.range(.265f, .325f), tint = r.range(-.8f, .8f);
            MaterialId mat = stage == 1 && r.chance(.16f) ? black : stage == 2 && r.chance(.04f) ? red : skin;
            constexpr int rings = 4, sides = 7;
            Basis g = Basis::from_normal(d);
            uint32_t base = uint32_t(m.positions.size());
            for (int a = 0; a <= rings; ++a)
                for (int b = 0; b < sides; ++b) {
                    float th = a * .56f, ph = kTwoPi * (b + .5f * (a % 2)) / sides;
                    Vec3 e = g.to_world(radial(ph) * std::sin(th) + up * std::cos(th));
                    m.positions.push_back(c + e * rad);
                    m.normals.push_back(e);
                    m.uvs.push_back({});
                    m.attrs.push_back({.sky_exposure = .6f, .color_jitter = tint});
                    if (!a) continue;
                    uint32_t p0 = base + uint32_t(a - 1) * sides + b, p1 = base + uint32_t(a - 1) * sides + (b + 1) % sides;
                    uint32_t q0 = p0 + sides, q1 = p1 + sides;
                    if (a > 1) {
                        m.indices.insert(m.indices.end(), {p0, q1, p1});
                        m.face_materials.push_back(mat);
                    }
                    m.indices.insert(m.indices.end(), {p0, q0, q1});
                    m.face_materials.push_back(mat);
                }
        }
    }

    void truss(int variant) {
        Prototype p;
        p.name = "Blackberry truss " + std::to_string(variant);
        Seed key = seed.child("truss", variant);
        Rng r(key);
        Mesh m;
        m.name = "Aggregate berries";
        m.default_part = fruit;
        auto stem = strands("Panicle axes", cane_green, fruit, false);
        auto sepals = strands("Reflexed sepals", calyx, fruit, true);
        float len = r.range(.075f, .12f);
        Vec3 tip{len, 0, -.2f * len};
        shoot(stem, {}, Vec3{len * .5f, 0, .012f}, tip, .0019f, .0012f);
        int count = r.range_int(7, 12);
        for (int i = 0; i < count; ++i) {
            Seed bud = key.child("berry", i);
            Rng q(bud);
            float t = i ? .3f + .68f * i / count : 1.f;
            Vec3 a = lerp(Vec3{}, tip, t) + up * (.012f * std::sin(kPi * t));
            float turn = i * divergence, drop = q.range(.05f, .7f);
            Vec3 d = normalize(Vec3{.55f, std::cos(turn), std::sin(turn) * .8f - drop});
            Vec3 b = a + d * q.range(.02f, .038f) - up * .004f;
            shoot(stem, a, lerp(a, b, .5f) + up * .003f, b, .0009f, .0008f);
            // The terminal berry ripens first and the basal ones follow.
            float ripe = t + q.range(-.35f, .3f) + 1.1f * (env.season - .55f);
            int stage = ripe > .66f ? 2 : ripe > .38f ? 1 : 0;
            Vec3 hang = normalize(d - up * .9f);
            berry(m, bud, b, hang, (stage == 2 ? .0088f : stage == 1 ? .0072f : .0055f) * q.range(.88f, 1.15f), stage);
            Basis f = Basis::from_normal(hang);
            for (int k = 0; k < 5; ++k) {
                Vec3 e = f.to_world(radial(k * kTwoPi / 5 + turn));
                sepals.add_strand({b, b + e * .005f, b + e * .0095f - hang * .003f}, {.0012f, .0017f, .0002f});
            }
        }
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(stem));
        p.curves.push_back(std::move(sepals));
        prototype(std::move(p), variant, trusses);
    }

    // Colliding arches pile into a lumpy mound with steep shoulders. Every
    // cane rests on or within this envelope.
    float mound(Vec3 p) const {
        Vec3 q = p + Vec3{4.3f, 1.7f, 0} * (1 + float(seed.value % 31));
        float r = length(Vec2{p.x / half.x, p.y / half.y}) * (1 + .30f * gradient_noise(q * .8f));
        float dome = std::pow(std::max(0.f, 1 - std::pow(r, 2.5f)), .58f);
        return height * dome * (.86f + .42f * gradient_noise(q * 1.15f) + .12f * gradient_noise(q * 2.6f));
    }

    // Distance in from the lit envelope. Dividing by the local gradient keeps
    // the vertical shoulders as leafy as the crown.
    float depth(Vec3 p) const {
        constexpr float e = .05f;
        float gx = (mound(p + Vec3{e, 0, 0}) - mound(p - Vec3{e, 0, 0})) / (2 * e);
        float gy = (mound(p + Vec3{0, e, 0}) - mound(p - Vec3{0, e, 0})) / (2 * e);
        return std::max(0.f, mound(p) - p.z) / std::sqrt(1 + gx * gx + gy * gy);
    }

    float ground(Vec3 p) const {
        float r = length(Vec2{p.x / (half.x + .15f), p.y / (half.y + .15f)}) + .12f * gradient_noise(p * 1.6f);
        float relief = .035f + .02f * gradient_noise(p * 2.2f) + .008f * gradient_noise(p * 11);
        return lerpf(relief, -.07f, smoothstep(.86f, 1.12f, r));
    }

    void prickles(CurveSet& set, Rng& r, Vec3 a, Vec3 b, float rad, Vec3 tip_dir) {
        Vec3 axis = normalize(b - a);
        Basis f = Basis::from_normal(axis);
        int count = std::max(1, int(length(b - a) / .0125f));
        for (int i = 0; i < count; ++i) {
            float t = (i + r.uniform()) / count, len = r.range(.0055f, .0098f);
            Vec3 d = f.to_world(radial(r.uniform() * kTwoPi));
            Vec3 p = lerp(a, b, t) + d * (rad * .7f);
            // Stout flattened bases narrow quickly and hook back down the cane.
            set.add_strand({p, p + d * (rad * .3f + len * .35f) - tip_dir * (len * .08f), p + d * (rad * .3f + len) - tip_dir * (len * .45f)},
                           {.0021f, .0011f, .00008f}, r.range(-.6f, .6f));
        }
    }

    void leaf(Seed key, Vec3 node, Vec3 along, bool floricane, float vigor) {
        Rng r(key);
        if (r.chance(bare) || r.chance(.9f * env.burn_severity)) return;
        // Deep shade inside the thicket kills leaves within a season.
        float light = std::exp(-5.2f * std::max(0.f, depth(node) - .1f));
        if (!r.chance(.1f + .9f * light)) return;
        constexpr float e = .06f;
        Vec3 slope{mound(node - Vec3{e, 0, 0}) - mound(node + Vec3{e, 0, 0}),
                   mound(node - Vec3{0, e, 0}) - mound(node + Vec3{0, e, 0}), 0};
        Vec3 sky = normalize(up * .42f + slope * (.5f / e) * .5f + Vec3{0, 0, .25f});
        Vec3 jitter = r.unit_sphere();
        float hand = r.chance(.5f) ? 1.f : -1.f, ahead = r.range(-.2f, .7f);
        Vec3 axis = normalize(cross(along, sky) * hand + along * ahead + sky * .35f + jitter * .5f);
        jitter = r.unit_sphere();
        Vec3 face = normalize(sky + jitter * .42f);
        InstanceState s;
        s.instance_id = uint32_t(key.value | 1);
        float patch = gradient_noise(node * 2.1f), bright = clampf(1 + .22f * patch + r.range(-.17f, .17f), .55f, 1.45f);
        float worn = r.chance(.045f + .1f * env.weathering * autumn) ? 1 : 0;
        s.tint_scale = Vec3{bright * (1 + 1.7f * worn + .12f * patch), bright * (1 + .15f * worn), bright * .9f};
        // The waxy cuticle sheds most of the film that wets the ground.
        s.moisture = -.45f * env.moisture;
        bool withering = r.chance(.015f + .22f * (1 - light));
        int id = withering ? withered + r.range_int(0, withered_variants - 1)
               : floricane ? trifoliate + r.range_int(0, trifoliate_variants - 1)
                           : palmate + r.range_int(0, palmate_variants - 1);
        out.instances[id].add(frame_at(node, axis, face, vigor * r.range(.8f, 1.2f)), s);
    }

    struct Path { std::vector<Vec3> p; std::vector<float> r; };

    // Canes shoot up from the crown, lodge on older growth at some level of
    // the pile, then follow its shoulder down until the tip touches soil.
    Path arch(Rng& r, Vec3 foot, Vec3 goal, float thick, float level) const {
        Path path;
        float span = length(Vec2{goal.x - foot.x, goal.y - foot.y});
        int steps = std::max(8, int((span + 1.2f * level * height) / .08f));
        Vec3 across = normalize(cross(up, goal - foot));
        float bow = r.range(-.24f, .24f) * span, phase = r.uniform() * 9, climb = r.range(.28f, .42f);
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            float s = .38f * t + .62f * t * t * (1.5f - .5f * t);
            Vec3 p = lerp(foot, goal, s) + across * (bow * std::sin(kPi * s));
            p += Vec3{gradient_noise({t * 5, phase, 1}), gradient_noise({t * 5, phase, 7}), 0} * (.11f * std::sin(kPi * t));
            float rise = std::sin(kHalfPi * std::min(1.f, t / climb));
            float perch = level * mound(p) * (1 + .12f * gradient_noise({t * 4, phase, 3}));
            p.z = std::max(lerpf(foot.z, perch, rise), ground(p) + .012f + thick);
            path.p.push_back(p);
            path.r.push_back(thick * (1 - .68f * t));
        }
        // The pile has kinks a stiff cane would span, so relax the heights.
        for (int pass = 0; pass < 4; ++pass)
            for (int i = 1; i < steps; ++i)
                path.p[i].z = .5f * path.p[i].z + .25f * (path.p[i - 1].z + path.p[i + 1].z);
        return path;
    }

    void thicket() {
        auto ruddy = strands("Primocanes", cane, canes, false);
        auto shade = strands("Shaded canes", cane_green, canes, false);
        auto grey = strands("Dead floricanes", husk, dead, false);
        auto hooks = strands("Cane prickles", prickle, thorns, true);
        auto stub = strands("Dead prickles", husk, thorns, true);
        int crowns = std::max(5, int(half.x * half.y * 5));
        std::vector<Vec3> feet;
        for (int i = 0; i < crowns; ++i) {
            Rng r(seed.child("crown", i));
            float a = i * divergence, d = std::sqrt((i + .5f) / crowns) * .7f;
            Vec3 p = radial(a) * d * Vec3{half.x, half.y, 0};
            float jx = r.range(-.12f, .12f), jy = r.range(-.12f, .12f);
            p += Vec3{jx, jy, 0};
            p.z = ground(p) - .05f;
            feet.push_back(p);
        }
        int count = int(half.x * half.y * 4 * 17 * density);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("cane", i);
            Rng r(key);
            Vec3 foot = feet[size_t(r.range_int(0, crowns - 1))];
            float yaw = r.uniform() * kTwoPi, fx = r.range(-.05f, .05f), fy = r.range(-.05f, .05f);
            foot += Vec3{fx, fy, 0};
            // Aim past the skirt so canes spill over the shoulders and root.
            Vec3 goal = radial(yaw) * Vec3{half.x, half.y, 0} * (.62f + .4f * std::sqrt(r.uniform()));
            goal.z = 0;
            bool withered_cane = r.chance(.24f), floricane = r.chance(.45f);
            float thick = r.range(.0042f, .0088f) * (withered_cane ? .85f : 1);
            float level = withered_cane ? r.range(.2f, .8f) : 1.03f - .75f * std::pow(r.uniform(), 1.7f);
            if (!withered_cane && r.chance(.07f)) level *= r.range(1.08f, 1.2f);
            Path path = arch(r, foot, goal, thick, level);
            // Upper, sunlit canes develop the purple-red anthocyanin blush.
            bool lit = level > .62f;
            auto& wood = withered_cane ? grey : lit || r.chance(.4f) ? ruddy : shade;
            wood.add_strand(path.p, path.r, r.range(-.6f, .6f));
            int n = int(path.p.size());
            for (int j = 1; j < n; ++j) {
                Vec3 a = path.p[size_t(j) - 1], b = path.p[size_t(j)], dir = normalize(b - a);
                Rng q(key.child("node", j));
                if (!withered_cane || j % 3 == 0) prickles(withered_cane ? stub : hooks, q, a, b, path.r[size_t(j)], dir);
                if (withered_cane) {
                    if (q.chance(.2f)) twiglet(grey, key.child("dead", j), a, dir, .1f, .0014f);
                    if (q.chance(.13f)) {
                        InstanceState s;
                        s.tint_scale = Vec3(q.range(.5f, 1.1f));
                        Vec3 axis = normalize(q.unit_sphere() - up * .9f), face = normalize(q.unit_sphere() + up * .3f);
                        out.instances[size_t(withered + q.range_int(0, withered_variants - 1))].add(frame_at(a, axis, face, q.range(.6f, .95f)), s);
                    }
                    continue;
                }
                if (j < 2) continue;
                float vigor = 1.08f - .32f * float(j) / n;
                leaf(key.child("leaf", j), b, dir, floricane, vigor);
                if (!floricane && !q.chance(.45f)) continue;
                lateral(floricane ? shade : wood, hooks, key.child("lateral", j), b, dir, path.r[size_t(j)], floricane);
            }
        }
        // This year's longest canes overtop the pile, then bow to the ground
        // well outside it. Their rooted tips are how the thicket advances.
        int runners = int((half.x + half.y) * 7.5f * density * (.4f + env.age));
        for (int i = 0; i < runners; ++i) {
            Seed key = seed.child("runner", i);
            Rng r(key);
            float yaw = i * divergence + r.range(-.3f, .3f), start = r.range(.25f, .7f), end = r.range(.98f, 1.2f);
            Vec3 dir = radial(yaw) * Vec3{half.x, half.y, 0}, a = dir * start, b = dir * end;
            float swerve = r.range(-.35f, .35f), crest = r.range(.28f, .62f), thick = r.range(.0044f, .0072f);
            a.z = std::max(.1f, mound(a) - .16f);
            float nod = r.range(0, .45f) * a.z;
            b.z = std::max(ground(b) + .01f, nod);
            Vec3 across = normalize(cross(up, dir));
            int steps = std::max(8, int((length(b - a) + crest) / .075f));
            std::vector<Vec3> path;
            std::vector<float> widths;
            for (int k = 0; k <= steps; ++k) {
                float t = float(k) / steps, u = 1 - t;
                Vec3 p = lerp(a, b, t) + across * (swerve * t * u) + up * (crest * 4 * u * std::pow(t, .8f));
                p += Vec3{gradient_noise({t * 4, float(i), 1}), gradient_noise({t * 4, float(i), 5}), 0} * .03f;
                path.push_back(p);
                widths.push_back(thick * (1 - .72f * t));
            }
            ruddy.add_strand(path, widths, r.range(-.2f, .7f));
            for (int k = 1; k <= steps; ++k) {
                Vec3 along = normalize(path[size_t(k)] - path[size_t(k) - 1]);
                Rng q(key.child("node", k));
                prickles(hooks, q, path[size_t(k) - 1], path[size_t(k)], widths[size_t(k)], along);
                if (k % 2 || q.chance(.35f)) leaf(key.child("leaf", k), path[size_t(k)], along, false, 1 - .55f * float(k) / steps);
            }
        }
        for (auto* c : {&ruddy, &shade, &grey, &hooks, &stub}) {
            c->vertices.shrink_to_fit();
            c->indices.shrink_to_fit();
            c->vertex_tints.shrink_to_fit();
            c->vertex_v.shrink_to_fit();
            out.curves.push_back(std::move(*c));
        }
    }

    void twiglet(CurveSet& set, Seed key, Vec3 a, Vec3 dir, float len, float width) {
        Rng r(key);
        Vec3 d = normalize(dir * .4f + r.unit_sphere());
        Vec3 b = a + d * (len * r.range(.5f, 1.8f));
        Vec3 mid = lerp(a, b, .5f) + r.unit_sphere() * (.12f * len);
        shoot(set, a, mid, b, width, width * .45f, r.range(-.5f, .5f));
    }

    // Side shoots push up through the canopy; floricane laterals end in fruit.
    void lateral(CurveSet& wood, CurveSet& hooks, Seed key, Vec3 a, Vec3 dir, float rad, bool floricane) {
        Rng r(key);
        float gap = depth(a);
        if (gap > .34f || r.chance(.2f)) return;
        Vec3 side = cross(dir, up) * (r.chance(.5f) ? 1.f : -1.f);
        float ahead = r.range(-.1f, .6f);
        Vec3 d = normalize(side + dir * ahead + up * (.45f + 1.3f * gap));
        float len = r.range(.12f, .3f) + .45f * gap;
        Vec3 b = a + d * len - up * (.18f * len);
        Vec3 mid = lerp(a, b, .5f) + up * (.1f * len);
        shoot(wood, a, mid, b, std::min(rad * .6f, .0032f), .0014f, r.range(-.5f, .5f));
        prickles(hooks, r, a, b, .002f, d);
        int count = 3 + int(len / .075f);
        for (int i = 1; i <= count; ++i) {
            float t = float(i) / count, u = 1 - t;
            Vec3 p = a * (u * u) + (mid * 2 - (a + b) * .5f) * (2 * t * u) + b * (t * t);
            leaf(key.child("leaf", i), p, d, floricane, .95f - .22f * t);
        }
        float bearing = smoothstep(.36f, .5f, env.season) * (1 - smoothstep(.8f, .93f, env.season));
        if (floricane && gap < .2f && r.chance(.21f * bearing)) {
            InstanceState s;
            s.instance_id = uint32_t(key.value | 1);
            Vec3 axis = normalize(d + r.unit_sphere() * .3f + up * .15f);
            out.instances[size_t(trusses + r.range_int(0, truss_variants - 1))].add(frame_at(b, axis, up, r.range(.9f, 1.2f)), s);
        }
    }

    void floor() {
        for (int i = 0; i < litter_variants; ++i) {
            Mesh m;
            m.name = "Shed leaflet";
            m.default_part = litter;
            m.double_sided = true;
            leaflet(m, nullptr, seed.child("shed", i), {-.03f, 0, .003f}, {1, 0, 0}, up, .062f, wither, .12f * i);
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = "Bramble litter " + std::to_string(i);
            p.meshes.push_back(std::move(m));
            prototype(std::move(p), i, fallen);
        }
        for (int i = 0; i < herb_variants; ++i) {
            auto live = strands("Couch grass", grass, herbs, true);
            auto old = strands("Cured grass", mat_id(B::DryGrass), herbs, true);
            Seed key = seed.child("herb", i);
            for (int j = 0; j < 70; ++j) {
                Rng r(key.child("blade", j));
                Vec2 d = r.disk();
                Vec3 base{d.x * .07f, d.y * .07f, -.025f}, dir = radial(r.uniform() * kTwoPi);
                float len = r.range(.08f, .3f), splay = r.range(.1f, .85f), w = r.range(.0011f, .0024f);
                float tint = r.range(-.9f, .9f);
                auto& set = r.chance(.2f + .35f * autumn) ? old : live;
                set.add_strand({base, base + up * (.42f * len) + dir * (.1f * len * splay), base + up * (.74f * len) + dir * (.42f * len * splay),
                                base + up * ((.95f - .3f * splay) * len) + dir * (len * splay)}, {w, w, w * .7f, w * .08f}, tint);
            }
            Prototype p;
            p.name = "Rank grass tuft " + std::to_string(i);
            p.curves.push_back(std::move(live));
            p.curves.push_back(std::move(old));
            prototype(std::move(p), i, tufts);
        }
        Mesh m;
        m.name = "Leaf mould";
        m.default_material = duff;
        m.default_part = soil;
        Vec2 size{half.x + .3f, half.y + .3f};
        int nx = int(size.x / .024f), ny = int(size.y / .024f);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{size.x * (2.f * i / nx - 1), size.y * (2.f * j / ny - 1), 0};
                p.z = ground(p);
                m.positions.push_back(p);
                m.attrs.push_back({.sky_exposure = .4f, .color_jitter = clampf(1.6f * gradient_noise(p * 9), -1, 1)});
                if (i && j) {
                    uint32_t k = uint32_t(m.positions.size()) - 1, w = uint32_t(nx) + 1;
                    m.indices.insert(m.indices.end(), {k - w - 1, k - w, k, k - w - 1, k, k - 1});
                }
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
        int count = int(size.x * size.y * 4 * (130 + 160 * autumn));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("fall", i));
            float x = r.range(-1, 1), y = r.range(-1, 1);
            Vec3 p{size.x * x, size.y * y, 0};
            p.z = ground(p);
            if (p.z < -.003f) continue;
            p.z += .004f + .01f * r.uniform();
            Vec3 axis = radial(r.uniform() * kTwoPi), jitter = r.unit_sphere();
            Vec3 face = normalize(up + jitter * .4f);
            axis = normalize(axis - face * dot(axis, face));
            float tone = r.range(.45f, 1.35f), warm = r.range(.8f, 1.05f), scale = r.range(.6f, 1.1f);
            InstanceState s;
            s.tint_scale = Vec3{tone, tone * warm, tone * warm * .9f};
            out.instances[size_t(fallen + r.range_int(0, litter_variants - 1))].add(frame_at(p, axis, face, scale), s);
        }
        auto points = geom_ops::poisson_disk(seed.child("verge"), size * -1.f, size, .085f);
        for (size_t i = 0; i < points.size(); ++i) {
            Rng r(seed.child("tuft", i));
            Vec3 p{points[i].x, points[i].y, 0};
            float roof = mound(p), patch = gradient_noise(p * 1.7f);
            float z = ground(p);
            if (z < -.05f || !r.chance((.62f + .7f * patch) * (1 - smoothstep(.12f, .6f, roof)))) continue;
            p.z = std::max(0.f, z);
            float roll = r.uniform() * kTwoPi, scale = r.range(.6f, 1.2f), tone = r.range(.75f, 1.2f);
            InstanceState s;
            s.tint_scale = Vec3{tone, tone, tone * .85f};
            out.instances[size_t(tufts + r.range_int(0, herb_variants - 1))].add(Mat4::translation(p) * Mat4::rotation_z(roll) * Mat4::scale(scale), s);
        }
    }

    void grow() {
        auto& h = out.terrain_hint;
        h.preferred_target_z = height * .45f;
        h.preferred_camera_dist = 5.6f;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 5;
        h.grass_density = 30;
        CutoutVolume pad;
        pad.half_extents = {half.x * .66f, half.y * .66f, 1};
        pad.blend_width = 1;
        pad.surface_material = mat_id(B::SierraSoil);
        out.cutouts.push_back(pad);
        for (int i = 0; i < palmate_variants; ++i) compound(i, 5, false);
        for (int i = 0; i < trifoliate_variants; ++i) compound(i, 3, false);
        for (int i = 0; i < withered_variants; ++i) compound(i, i % 2 ? 5 : 3, true);
        for (int i = 0; i < truss_variants; ++i) truss(i);
        thicket();
        floor();
        out.estimated_mass_kg = 5.5 * 4 * half.x * half.y * height;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "blackberry_bramble";
    out.category = "vegetation.shrub";
    Bramble(out, env, seed, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("blackberry_bramble", "vegetation.shrub", "Himalayan blackberry thicket with arching thorny canes (Rubus armeniacus)", generate)
