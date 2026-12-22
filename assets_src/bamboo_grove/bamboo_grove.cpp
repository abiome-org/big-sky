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
constexpr int spray_variants = 14;
constexpr int crest_variants = 4;
constexpr int litter_variants = 7;
constexpr int husk_variants = 5;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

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

struct Grove {
    AssetGeometry& out;
    const EnvState& env;
    Seed seed;
    PartId culms = out.register_part("Segmented living culms", "bamboo.culm");
    PartId spent = out.register_part("Dead standing culms", "bamboo.deadwood");
    PartId twigs = out.register_part("Nodal branches", "bamboo.branch");
    PartId leaves = out.register_part("Lance-shaped foliage", "bamboo.foliage");
    PartId sheaths = out.register_part("Culm sheaths", "bamboo.sheath");
    PartId shoots = out.register_part("Emerging shoots", "bamboo.shoot");
    PartId straw = out.register_part("Fallen leaf straw", "ground.litter");
    PartId soil = out.register_part("Rhizome mat", "ground.soil");
    std::array<MaterialId, 4> greens;
    MaterialId lacquer, bleached, branch, dry, husk, floor_mat;
    float half, height, density;
    int count, sprays = 0, crests = 0, litters = 0, husks = 0;

    Grove(AssetGeometry& out, const EnvState& env, Seed seed, const AssetParams& params)
        : out(out), env(env), seed(seed) {
        half = .5f * clampf(params.get_float("size", 4), 1.2f, 12);
        height = clampf(params.get_float("height", 6.1f + 3.3f * env.age), 2, 13);
        count = int(clampf(params.get_float("culms", (24 + 16 * env.age) * half * half / 4), 3, 220));
        density = clampf(params.get_float("density", 1), .2f, 1.6f);
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        // Evergreen, but the old leaves yellow and drop during the spring
        // flush, and hard winters bleach the margins.
        float tired = .16f * std::exp(-70 * (env.season - .28f) * (env.season - .28f)) + .2f * (1 - smoothstep(.05f, .18f, env.season));
        for (int i = 0; i < int(greens.size()); ++i) {
            auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
            leaf.name = "Phyllostachys lamina " + std::to_string(i);
            float tone = .84f + .13f * i;
            Vec3 color = lerp(Vec3{.060f, .112f, .024f} * tone, {.30f, .23f, .07f}, tired + (i == 3 ? .07f : 0));
            leaf.reflectance = Spectrum12::from_rgb_and_nir(color, .50f);
            leaf.transmittance = Spectrum12::from_rgb_and_nir(Vec3{.066f, .148f, .013f} * tone, .42f);
            leaf.weathering_tint = {.095f, .118f, .036f};
            leaf.roughness = .45f;
            leaf.coat_weight = .2f;
            leaf.coat_roughness = .3f;
            leaf.bump_strength = .03f;
            greens[i] = lib.register_material(leaf);
        }
        auto dead = lib.get(mat_id(B::DryGrass));
        dead.name = "Bamboo leaf straw";
        dead.reflectance = Spectrum12::from_rgb_and_nir({.36f, .262f, .138f}, .47f);
        dead.transmittance = Spectrum12::from_rgb_and_nir({.13f, .09f, .035f}, .3f);
        dead.weathering_tint = {.19f, .145f, .09f};
        dry = lib.register_material(dead);
        dead.name = "Papery culm sheath";
        dead.reflectance = Spectrum12::from_rgb_and_nir({.315f, .212f, .115f}, .45f);
        dead.transmittance = Spectrum12::from_rgb_and_nir({.06f, .036f, .014f}, .22f);
        husk = lib.register_material(dead);

        auto solid = [&](const char* name, Vec3 rgb, float nir, float rough, float coat, MicroDetailType d) {
            auto m = lib.get(mat_id(B::WeatheredTimber));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.weathering_tint = rgb * .68f;
            m.roughness = rough;
            m.coat_weight = coat;
            m.coat_roughness = .19f;
            m.bump_scale = 34;
            m.bump_strength = .025f;
            m.micro_detail = d;
            m.density_kg_m3 = 640;
            m.combustibility = .72f;
            return lib.register_material(m);
        };
        lacquer = solid("Silica-polished culm wall", {.145f, .185f, .042f}, .47f, .34f, .42f, MicroDetailType::WoodGrain);
        bleached = solid("Bleached dead culm", {.35f, .285f, .185f}, .48f, .68f, .06f, MicroDetailType::WoodGrain);
        branch = solid("Green nodal twig", {.155f, .175f, .05f}, .46f, .42f, .25f, MicroDetailType::WoodGrain);
        auto humus = lib.get(mat_id(B::PineDuffLitter));
        humus.name = "Bamboo leaf mould";
        humus.reflectance = Spectrum12::from_rgb_and_nir({.128f, .088f, .048f}, .23f);
        humus.weathering_tint = {.075f, .055f, .033f};
        floor_mat = lib.register_material(humus);
    }

    int prototype(Prototype p, int variant, int& first) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        if (!variant) first = int(id);
        return int(id);
    }

    // Lance-shaped blade on a short pseudopetiole. The broad rounded base
    // tapers for most of its length into a drawn-out point that hangs.
    void blade(Mesh& m, Seed key, Vec3 base, Vec3 axis, Vec3 normal, float len, MaterialId mat, bool dead) {
        Rng r(key);
        constexpr int rows = 10;
        float width = len * r.range(.066f, .088f);
        float hang = dead ? r.range(-.1f, .12f) : r.range(.18f, .62f);
        float fold = dead ? r.range(.2f, 1.2f) : r.range(.08f, .4f);
        float twist = r.range(-.7f, .7f) * (dead ? 2.f : 1.f), tint = r.range(-.75f, .75f), curl = r.range(-.12f, .12f);
        Vec3 side0 = normalize(cross(normal, axis));
        Vec3 pos = base, dir = axis;
        for (int i = 0; i <= rows; ++i) {
            float t = float(i) / rows;
            if (i) {
                dir = normalize(dir + (dead ? normal * -1.f : up * -1.f) * (hang * .19f * t) + side0 * (curl * .15f));
                pos += dir * (len / rows);
            }
            Vec3 side = normalize(side0 - dir * dot(side0, dir)), face = cross(dir, side);
            float roll = twist * t * t;
            Vec3 s = side * std::cos(roll) + face * std::sin(roll), n = cross(dir, s);
            float w = width * smoothstep(-.02f, .13f, t) * std::pow(std::max(0.f, 1 - std::pow(t, 1.9f)), .72f) + .0005f;
            for (int j = -1; j <= 1; ++j) {
                m.positions.push_back(pos + s * (j * w) + n * (std::abs(j) * fold * w * .6f));
                m.uvs.push_back({.5f + .5f * j, .2f + .6f * t});
                SurfaceAttrs a;
                a.sky_exposure = .7f;
                a.color_jitter = clampf(tint + (j ? -.1f : .35f) + .25f * t, -1, 1);
                m.attrs.push_back(a);
                if (i && j > -1) {
                    uint32_t k = uint32_t(m.positions.size()) - 1;
                    m.indices.insert(m.indices.end(), {k - 4, k - 1, k, k - 4, k, k - 3});
                    m.face_materials.insert(m.face_materials.end(), {mat, mat});
                }
            }
        }
    }

    // Foliage leaves fan from the last sheaths of each twiglet in twos to
    // fives, arranged flat like an open hand and drooping under their weight.
    void hand(Mesh& m, CurveSet& petioles, Seed key, Vec3 tip, Vec3 dir, int tone) {
        Rng r(key);
        int blades = r.range_int(3, 5);
        Vec3 flat = normalize(dir * Vec3{1, 1, .25f} + r.unit_sphere() * .12f);
        Vec3 across = normalize(cross(up, flat));
        for (int i = 0; i < blades; ++i) {
            Rng q(key.child("leaf", i));
            float hand_side = i % 2 ? 1.f : -1.f;
            float back = .011f * float((i + 1) / 2) * (i ? 1.f : 0.f);
            float open = i ? (.38f + .23f * float(i / 2)) * hand_side : 0;
            open += q.range(-.16f, .16f);
            float drop = q.range(.02f, .5f);
            Vec3 axis = normalize(flat * std::cos(open) + across * std::sin(open) - up * drop);
            Vec3 foot = tip - dir * back;
            Vec3 neck = foot + axis * .004f;
            petioles.add_strand({foot, neck}, {.0007f, .0006f});
            Vec3 face = normalize(up + q.unit_sphere() * .42f);
            float len = q.range(.072f, .122f) * (i ? 1 : 1.08f);
            int shade = std::clamp(tone + q.range_int(-1, 1), 0, int(greens.size()) - 1);
            blade(m, key.child("blade", i), neck, axis, face, len, greens[size_t(shade)], false);
        }
    }

    // One nodal branch, one metre long along +X and already bowed so that its
    // foliage hangs correctly after a yaw about the culm.
    void spray(int variant, bool terminal) {
        Prototype p;
        p.name = (terminal ? "Culm crest " : "Nodal branch ") + std::to_string(variant);
        auto wood = strands("Jointed twigs", branch, twigs, false);
        auto petioles = strands("Pseudopetioles", branch, leaves, true);
        Mesh m;
        m.name = "Bamboo blades";
        m.default_part = leaves;
        m.double_sided = true;
        Seed key = seed.child(terminal ? "crest" : "spray", variant);
        Rng r(key);
        float rise = terminal ? 1.25f : r.range(.72f, 1.05f), droop = r.range(.7f, 1.35f), sweep = r.range(-.2f, .2f);
        constexpr int joints = 9;
        std::vector<Vec3> path{{}};
        std::vector<float> widths{.0036f};
        std::vector<Vec3> dirs;
        for (int i = 1; i <= joints; ++i) {
            float t = float(i) / joints, a = rise - droop * t * t;
            float zig = (i % 2 ? .1f : -.1f) + sweep * t;
            Vec3 d = normalize(Vec3{std::cos(a), zig, std::sin(a)});
            path.push_back(path.back() + d * (1.f / joints));
            widths.push_back(.0036f * (1 - .74f * t));
            dirs.push_back(d);
        }
        wood.add_strand(path, widths, r.range(-.3f, .3f));
        int tone = variant % 3;
        for (int i = 2; i <= joints; ++i) {
            Vec3 at = path[size_t(i)], d = dirs[size_t(i) - 1];
            // Knuckle at the joint.
            wood.add_strand({at - d * .004f, at, at + d * .004f}, {widths[size_t(i)], widths[size_t(i)] * 1.5f, widths[size_t(i)]});
            int forks = i == joints ? 1 : 2;
            for (int j = 0; j < forks; ++j) {
                Seed bud = key.child("fork", i * 4 + j);
                Rng q(bud);
                float hand_side = (i + j) % 2 ? 1.f : -1.f;
                float spread = i == joints ? q.range(-.2f, .2f) : hand_side * q.range(.55f, 1.05f), lift = q.range(-.25f, .4f);
                Vec3 side = normalize(cross(up, d));
                Vec3 e = normalize(d * std::cos(spread) + side * std::sin(spread) + up * lift);
                float len = q.range(.14f, .3f) * (1.18f - .55f * float(i) / joints);
                Vec3 b = at + e * len - up * (.22f * len);
                Vec3 mid = lerp(at, b, .5f) + up * (.07f * len);
                shoot(wood, at, mid, b, .0015f, .0008f, q.range(-.4f, .4f));
                Vec3 tail = normalize(b - mid);
                hand(m, petioles, bud.child("tip"), b, tail, tone);
                int extra = q.range_int(1, 2);
                for (int k = 0; k < extra; ++k) {
                    Rng c(bud.child("twiglet", k));
                    float t = .38f + .3f * k, turn = (k % 2 ? 1.f : -1.f) * c.range(.5f, .95f), l = c.range(.04f, .1f);
                    Vec3 foot = lerp(at, b, t) + up * (.07f * len * 4 * t * (1 - t) * .5f);
                    Vec3 f = normalize(e * std::cos(turn) + normalize(cross(up, e)) * std::sin(turn) + up * .1f);
                    Vec3 tip = foot + f * l;
                    shoot(wood, foot, lerp(foot, tip, .5f), tip, .0009f, .0007f);
                    hand(m, petioles, bud.child("hand", k), tip, f, tone);
                }
            }
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(wood));
        p.curves.push_back(std::move(petioles));
        prototype(std::move(p), variant, terminal ? crests : sprays);
    }

    float ground(Vec3 p) const {
        float r = std::pow(std::pow(std::abs(p.x / half), 3.f) + std::pow(std::abs(p.y / half), 3.f), 1 / 3.f);
        float mat = .045f + .032f * gradient_noise(p * 1.7f) + .012f * gradient_noise(p * 6) + .005f * gradient_noise(p * 19);
        return lerpf(mat, -.09f, smoothstep(.82f, 1.3f, r + .2f * gradient_noise(p * 1.3f)));
    }

    struct Culm {
        Vec3 foot, lean, nod;
        float height, radius, phase;

        Vec3 at(float s) const {
            float t = std::max(0.f, s) / height, bend = std::pow(t, 2.7f);
            Vec3 p = foot + up * s + lean * s + nod * (bend * height);
            p.z -= length(nod) * bend * height * .42f;
            return p + Vec3{std::sin(s * 1.3f + phase), std::cos(s * 1.1f + phase), 0} * (.011f * std::min(1.f, s));
        }
        Vec3 axis(float s) const { return normalize(at(s + .02f) - at(s - .02f)); }
        float girth(float s) const {
            float t = saturate(s / height);
            return radius * (1.06f - .1f * std::exp(-5 * s)) * std::pow(1.012f - t, .72f) + .0012f;
        }
    };

    void grow_culm(Mesh& m, CurveSet& roots, int index, Vec3 foot, float spread) {
        Seed key = seed.child("culm", index);
        Rng r(key);
        Culm c;
        c.foot = foot;
        float youth = r.uniform();
        c.height = height * (1.04f - .36f * std::pow(r.uniform(), 1.8f)) * (1 - .1f * spread);
        c.radius = .00262f * c.height * r.range(.86f, 1.14f);
        c.phase = r.uniform() * kTwoPi;
        Vec3 outward = length(foot) > .2f ? normalize(Vec3{foot.x, foot.y, 0}) : radial(c.phase);
        float az = r.uniform() * kTwoPi, slant = r.range(0, .052f);
        c.lean = outward * (.009f * spread) + radial(az) * slant + Vec3{.1f * env.wind_damage, 0, 0};
        float turn = r.range(-2.7f, 2.7f), weight = r.range(.025f, .115f);
        Vec3 fall{outward.x * std::cos(turn) - outward.y * std::sin(turn), outward.x * std::sin(turn) + outward.y * std::cos(turn), 0};
        c.nod = fall * (weight + .3f * env.snow_load) + Vec3{.22f * env.wind_damage, 0, 0};
        bool dead = r.chance(.07f + .05f * env.weathering + .5f * env.burn_severity);
        float broken = dead && r.chance(.55f) ? c.height * r.range(.25f, .7f) : c.height;
        MaterialId wall = dead ? bleached : lacquer;
        PartId part = dead ? spent : culms;

        // Culms emerge green and turn gold in the sun with age.
        float gold = saturate(.16f + .62f * youth + .25f * (env.age - .6f));
        Vec3 fresh{.088f, .150f, .031f}, ripe{.295f, .245f, .060f};
        Vec3 base_color = lerp(fresh, ripe, gold * gold);
        if (dead) base_color = Vec3{.35f, .285f, .185f} * r.range(.68f, 1.12f);

        constexpr int sides = 14;
        std::vector<float> knots{-.16f};
        // Golden bamboo is known by the crowded, swollen joints at its base.
        float s = -.16f, longest = r.range(.225f, .3f);
        int crowded = r.range_int(3, 8), k = 0;
        while (s < broken - .05f) {
            float t = std::max(0.f, s) / c.height;
            float step = k < crowded ? r.range(.035f, .085f) : longest * (1 - .68f * t * t) * smoothstep(-.55f, .22f, t) * r.range(.93f, 1.06f);
            s += std::max(.03f, step);
            knots.push_back(std::min(s, broken));
            ++k;
        }
        uint32_t last = 0;
        bool started = false;
        Vec3 tangent = Basis::from_normal(up).tangent;
        float groove_side = r.uniform() * kTwoPi;
        float first_branch = c.height * r.range(.17f, .31f);
        auto ring = [&](float at, float scale, float groove, float bloom, float stain, float groove_angle) {
            Vec3 center = c.at(at), n = c.axis(at);
            tangent = normalize(tangent - n * dot(n, tangent));
            Vec3 bit = cross(n, tangent);
            float rad = c.girth(at) * scale;
            uint32_t start = uint32_t(m.positions.size());
            for (int i = 0; i < sides; ++i) {
                float a = kTwoPi * i / sides;
                float d = std::remainder(a - groove_angle, kTwoPi);
                float dent = groove * .2f * std::exp(-7 * d * d);
                Vec3 p = center + (tangent * std::cos(a) + bit * std::sin(a)) * (rad * (1 - dent));
                m.positions.push_back(p);
                SurfaceAttrs v;
                v.height_above_ground = std::max(0.f, at);
                v.sky_exposure = .35f + .5f * saturate(at / c.height);
                v.drip_factor = .1f;
                v.color_jitter = clampf(.8f * gradient_noise(p * 9) + .35f * gradient_noise({a * 3, at * 1.2f, c.phase}), -1, 1);
                v.wear = .1f * env.weathering * (1 - saturate(at));
                m.attrs.push_back(v);
                // The sulcus above each branch stays green after the wall fades.
                float shade = std::exp(-6 * d * d) * groove;
                Vec3 rgb = dead ? base_color : lerp(base_color, fresh, .75f * shade);
                float sunny = .5f + .5f * std::cos(a - c.phase);
                if (!dead) rgb = lerp(rgb, ripe, .22f * sunny * gold);
                rgb = lerp(rgb, {.43f, .45f, .39f}, bloom * (dead ? .1f : .6f));
                rgb = lerp(rgb, {.095f, .067f, .034f}, stain);
                // Algae and splash darken the first half metre.
                rgb = lerp(rgb, rgb * Vec3{.5f, .58f, .5f}, .8f * std::exp(-3.5f * std::max(0.f, at)));
                m.vertex_albedo.push_back({rgb, lerpf(.48f, .3f, stain)});
            }
            if (started)
                for (int i = 0; i < sides; ++i) {
                    uint32_t a = last + uint32_t(i), b = last + uint32_t((i + 1) % sides);
                    m.indices.insert(m.indices.end(), {a, b, b - last + start, a, b - last + start, a - last + start});
                    m.face_materials.insert(m.face_materials.end(), {wall, wall});
                    m.face_parts.insert(m.face_parts.end(), {part, part});
                }
            last = start;
            started = true;
        };
        float yaw = groove_side;
        for (size_t i = 0; i + 1 < knots.size(); ++i) {
            float a = knots[i], len = knots[i + 1] - a;
            bool fertile = a > first_branch && !dead;
            // Branch buds alternate sides from node to node.
            yaw = groove_side + (i % 2 ? kPi : 0) + r.range(-.2f, .2f);
            float swell = i < size_t(crowded) ? 1.15f : 1.085f;
            float g = fertile ? 1.f : 0.f;
            float lip = std::min(.0035f, .06f * len);
            ring(a, 1.075f, 0, .05f, .75f, yaw);
            ring(a + lip, 1.012f, g * .3f, .3f, .12f, yaw);
            ring(a + 2.6f * lip, swell, g * .6f, .12f, .05f, yaw);
            ring(a + 5.2f * lip, 1.0f, g, 0, 0, yaw);
            ring(a + .55f * len, .985f, g * .9f, 0, 0, yaw);
            ring(a + len - std::min(.026f, .25f * len), .99f, g * .6f, .08f, 0, yaw);
            ring(a + len - .06f * len - .001f, .995f, g * .3f, .85f, 0, yaw);
            if (!fertile || i == 0) continue;
            nodal_branches(key.child("node", i), c, a + 2.6f * lip, tangent, yaw, index);
        }
        // Close the tip or the splintered break.
        uint32_t hub = uint32_t(m.positions.size());
        m.positions.push_back(c.at(broken + .002f));
        m.attrs.push_back({.sky_exposure = .8f});
        m.vertex_albedo.push_back({base_color * .6f, .35f});
        for (int i = 0; i < sides; ++i) {
            m.indices.insert(m.indices.end(), {last + uint32_t(i), last + uint32_t((i + 1) % sides), hub});
            m.face_materials.push_back(wall);
            m.face_parts.push_back(part);
        }
        if (!dead) {
            InstanceState st;
            st.instance_id = uint32_t(index + 1);
            Vec3 tip = c.at(c.height - .16f);
            Vec3 d = c.axis(c.height - .1f);
            float spin = std::atan2(d.y, d.x), size = r.range(.5f, .72f);
            out.instances[size_t(crests + r.range_int(0, crest_variants - 1))].add(
                Mat4::translation(tip) * Mat4::rotation_z(spin) * Mat4::scale(size), st);
        }
        // Adventitious root stubs ring the lowest joints.
        for (int i = 0; i < 26; ++i) {
            float a = r.uniform() * kTwoPi, z = r.range(-.02f, .07f), len = r.range(.012f, .05f);
            Vec3 p = c.at(z) + radial(a) * (c.girth(z) * .9f), q = p + (radial(a) - up * .9f) * len;
            shoot(roots, p, lerp(p, q, .5f) + up * (.1f * len), q, .0021f, .0009f, r.range(-.8f, .2f));
        }
    }

    // Two unequal branches rise from every upper node; high on the culm they
    // shorten, which gives the plume its narrow, nodding outline.
    void nodal_branches(Seed key, const Culm& c, float s, Vec3 tangent, float yaw, int index) {
        Rng r(key);
        float t = s / c.height;
        Vec3 n = c.axis(s), bit = cross(n, tangent);
        float open = saturate((t - .2f) / .22f);
        float reach = (.4f + .7f * open) * (1.08f - .7f * smoothstep(.55f, 1, t)) * height / 8.f;
        for (int j = 0; j < 2; ++j) {
            Rng q(key.child("branch", j));
            if (!q.chance((j ? .86f : .97f) * density * (1 - .55f * env.wind_damage) * (1 - .92f * env.burn_severity))) continue;
            float a = yaw + (j ? .34f : -.3f) + q.range(-.2f, .2f);
            Vec3 d = tangent * std::cos(a) + bit * std::sin(a);
            Vec3 p = c.at(s) + d * (c.girth(s) * .8f);
            float spin = std::atan2(d.y, d.x), pitch = q.range(-.22f, .3f) + .3f * env.snow_load;
            float size = reach * (j ? .7f : 1) * q.range(.8f, 1.16f), roll = q.range(-.3f, .3f);
            InstanceState st;
            st.instance_id = uint32_t(index + 1);
            float tone = q.range(.82f, 1.16f), warm = .12f * gradient_noise(p * .9f) + q.range(-.05f, .07f);
            st.tint_scale = Vec3{tone * (1 + warm), tone, tone * (1 - warm)};
            // Leaf size is fixed by the species, so stretch only the reach.
            float leaf = std::max(size, .52f);
            out.instances[size_t(sprays + q.range_int(0, spray_variants - 1))].add(
                Mat4::translation(p) * Mat4::rotation_z(spin) * Mat4::rotation_y(pitch) * Mat4::rotation_x(roll) *
                    Mat4::scale({size, leaf, leaf}), st);
        }
    }

    Mesh sheath(Seed key, float len, float width, float curl, MaterialId mat, PartId part) {
        Rng r(key);
        Mesh m;
        m.name = "Culm sheath";
        m.default_material = mat;
        m.default_part = part;
        m.double_sided = true;
        constexpr int rows = 14, cols = 8;
        float bow = r.range(-.12f, .2f), twist = r.range(-.5f, .5f);
        for (int i = 0; i <= rows; ++i)
            for (int j = 0; j <= cols; ++j) {
                float t = float(i) / rows, u = 2.f * j / cols - 1;
                float w = width * (1 - std::pow(t, 2.2f)) * (.86f + .14f * std::sin(kPi * t)) + .0012f;
                float a = u * curl * (1 + .4f * t), rad = w / curl;
                Vec3 p{t * len, rad * std::sin(a), rad * (1 - std::cos(a))};
                float roll = twist * t;
                p = {p.x, p.y * std::cos(roll) - p.z * std::sin(roll), p.y * std::sin(roll) + p.z * std::cos(roll) + bow * len * t * t};
                m.positions.push_back(p);
                m.uvs.push_back({.5f + .5f * u, t});
                float fleck = gradient_noise({t * 9, u * 5, float(key.value % 17)});
                m.attrs.push_back({.sky_exposure = .5f, .color_jitter = clampf(.4f * float(j % 2) + 1.2f * fleck, -1, 1)});
                if (i && j) {
                    uint32_t k = uint32_t(m.positions.size()) - 1, n = cols + 1;
                    m.indices.insert(m.indices.end(), {k - n - 1, k, k - n, k - n - 1, k - 1, k});
                }
            }
        geom_ops::compute_normals(m);
        return m;
    }

    void floor() {
        Mesh m;
        m.name = "Leaf mould";
        m.default_material = floor_mat;
        m.default_part = soil;
        float span = half * 1.36f;
        int n = int(2 * span / .036f);
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p{span * (2.f * i / n - 1), span * (2.f * j / n - 1), 0};
                p.z = ground(p);
                m.positions.push_back(p);
                m.attrs.push_back({.sky_exposure = .5f, .color_jitter = clampf(1.7f * gradient_noise(p * 8), -1, 1)});
                if (i && j) {
                    uint32_t k = uint32_t(m.positions.size()) - 1, w = uint32_t(n) + 1;
                    m.indices.insert(m.indices.end(), {k - w - 1, k - w, k, k - w - 1, k, k - 1});
                }
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        for (int i = 0; i < litter_variants; ++i) {
            Mesh f;
            f.name = "Straw blades";
            f.default_part = straw;
            f.double_sided = true;
            Seed key = seed.child("straw", i);
            for (int j = 0; j < 30; ++j) {
                Rng r(key.child("fallen", j));
                Vec2 d = r.disk();
                Vec3 p{d.x * .13f, d.y * .13f, r.range(.001f, .016f)}, axis = radial(r.uniform() * kTwoPi);
                axis = normalize(axis + up * r.range(-.05f, .12f));
                Vec3 face = normalize(up + r.unit_sphere() * .45f);
                float len = r.range(.06f, .115f);
                blade(f, key.child("blade", j), p, axis, face, len, dry, true);
            }
            geom_ops::compute_normals(f);
            Prototype p;
            p.name = "Bamboo straw " + std::to_string(i);
            p.meshes.push_back(std::move(f));
            prototype(std::move(p), i, litters);
        }
        for (int i = 0; i < husk_variants; ++i) {
            Seed key = seed.child("husk", i);
            Rng r(key);
            float len = r.range(.13f, .27f), width = r.range(.028f, .042f), curl = r.range(.7f, 1.9f);
            Prototype p;
            p.name = "Shed culm sheath " + std::to_string(i);
            p.meshes.push_back(sheath(key, len, width, curl, husk, sheaths));
            prototype(std::move(p), i, husks);
        }
        auto points = geom_ops::poisson_disk(seed.child("litter"), {-span, -span}, {span, span}, .088f);
        for (size_t i = 0; i < points.size(); ++i) {
            Rng r(seed.child("drop", i));
            Vec3 p{points[i].x, points[i].y, 0};
            float z = ground(p), fringe = std::pow(saturate((z + .088f) / .12f), 1.5f);
            if (!r.chance(fringe * (.8f + .5f * gradient_noise(p * 2.2f)))) continue;
            p.z = std::max(z, 0.f) + .002f;
            float yaw = r.uniform() * kTwoPi, size = r.range(.85f, 1.2f), tone = r.range(.5f, 1.15f), grey = r.range(.0f, .25f);
            InstanceState s;
            s.tint_scale = Vec3{tone * (1 - .3f * grey), tone, tone * (1 + .5f * grey)};
            out.instances[size_t(litters + r.range_int(0, litter_variants - 1))].add(
                Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(size), s);
        }
        int shed = int(half * half * 4 * 7);
        for (int i = 0; i < shed; ++i) {
            Rng r(seed.child("shed", i));
            float x = r.range(-1.05f, 1.05f), y = r.range(-1.05f, 1.05f);
            Vec3 p{x * half, y * half, 0};
            p.z = ground(p) + .014f;
            if (p.z < .01f) continue;
            float yaw = r.uniform() * kTwoPi, roll = r.range(-.5f, .5f), tone = r.range(.6f, 1.2f);
            if (r.chance(.45f)) roll += kPi;
            if (std::abs(roll) > 2) p.z += .02f;
            InstanceState s;
            s.tint_scale = Vec3{tone, tone * .97f, tone * .93f};
            out.instances[size_t(husks + r.range_int(0, husk_variants - 1))].add(
                Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll), s);
        }
    }

    // Spring shoots spear through the straw wrapped in overlapping sheaths.
    void new_shoots() {
        float spring = std::exp(-55 * (env.season - .33f) * (env.season - .33f));
        int total = 2 + int(9 * spring);
        for (int i = 0; i < total; ++i) {
            Seed key = seed.child("shoot", i);
            Rng r(key);
            float a = i * divergence + 2, d = half * r.range(.35f, .95f), tall = r.range(.16f, .55f), rad = r.range(.013f, .02f);
            Vec3 p = radial(a) * d;
            p.z = ground(p) - .03f;
            Mesh cone;
            cone.name = "Bamboo shoot";
            int layers = 6 + int(tall * 14);
            for (int k = 0; k < layers; ++k) {
                float t = float(k) / layers, w = rad * std::pow(1 - .93f * t, .8f);
                Mesh wrap = sheath(key.child("wrap", k), tall * (1.3f - t) * .55f + .03f, w * 2.4f, 2.5f, husk, shoots);
                Mat4 xf = Mat4::translation(up * (tall * t)) * Mat4::rotation_z(k * kPi + r.range(-.4f, .4f)) *
                          Mat4::translation({w * .96f, 0, 0}) * Mat4::rotation_y(-kHalfPi - .06f);
                geom_ops::append_mesh(cone, wrap, xf, r.range(-.3f, .3f));
            }
            cone.double_sided = true;
            cone.default_material = husk;
            cone.default_part = shoots;
            for (auto& v : cone.positions) v += p;
            out.meshes.push_back(std::move(cone));
        }
    }

    void grow() {
        auto& h = out.terrain_hint;
        h.preferred_target_z = height * .48f;
        h.preferred_camera_dist = height * 1.6f;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 3.6f;
        h.grass_density = 14;
        CutoutVolume pad;
        pad.half_extents = {half * .8f, half * .8f, 1};
        pad.blend_width = 1.2f;
        pad.surface_material = mat_id(B::SierraSoil);
        out.cutouts.push_back(pad);

        for (int i = 0; i < spray_variants; ++i) spray(i, false);
        for (int i = 0; i < crest_variants; ++i) spray(i, true);
        Mesh wall;
        wall.name = "Bamboo culms";
        auto roots = strands("Root stubs", bleached, culms, false);
        // Rank candidate sites by clonal vigour and keep the requested count.
        auto sites = geom_ops::poisson_disk(seed.child("rhizome"), {-half * .93f, -half * .93f}, {half * .93f, half * .93f}, 1.3f * half / std::sqrt(float(count)));
        std::vector<std::pair<float, Vec3>> ranked;
        for (size_t i = 0; i < sites.size(); ++i) {
            Vec3 p{sites[i].x, sites[i].y, 0};
            float jitter = Rng(seed.child("vigour", i)).range(-.22f, .22f);
            float r = length(p) / half;
            ranked.push_back({.3f * r * r - .7f * gradient_noise(p * .95f + Vec3{3, 7, 2}) + jitter, p});
        }
        std::sort(ranked.begin(), ranked.end(), [](auto& a, auto& b) { return a.first < b.first; });
        ranked.resize(std::min(ranked.size(), size_t(count)));
        for (size_t i = 0; i < ranked.size(); ++i) {
            Vec3 p = ranked[i].second;
            float spread = std::min(1.f, length(p) / half);
            p.z = std::max(0.f, ground(p));
            grow_culm(wall, roots, int(i), p, spread);
        }
        geom_ops::compute_normals(wall);
        wall.positions.shrink_to_fit();
        wall.attrs.shrink_to_fit();
        wall.indices.shrink_to_fit();
        wall.vertex_albedo.shrink_to_fit();
        wall.face_materials.shrink_to_fit();
        wall.face_parts.shrink_to_fit();
        out.meshes.push_back(std::move(wall));
        out.curves.push_back(std::move(roots));
        floor();
        new_shoots();
        out.estimated_mass_kg = double(ranked.size()) * .031 * height * height;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "bamboo_grove";
    out.category = "vegetation.shrub";
    Grove(out, env, seed, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("bamboo_grove", "vegetation.shrub", "Golden bamboo grove with segmented culms (Phyllostachys aurea)", generate)
