#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden = 2.39996323f;
constexpr int spray_variants = 9;
constexpr int plume_variants = 6;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

// +Z follows the shoot and -X turns toward the ground, so a prototype that
// sags along -X always hangs the right way.
Mat4 hang(Vec3 p, Vec3 axis, float yaw, float scale) {
    Vec3 z = normalize(axis);
    Vec3 x = up - z * z.z;
    x = length_sq(x) > 1e-5f ? normalize(x) : Basis::from_normal(z).tangent;
    x = normalize(x * std::cos(yaw) + cross(z, x) * std::sin(yaw));
    return Mat4::from_basis(x * scale, cross(z, x) * scale, z * scale, p);
}

struct Saltcedar {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph frame;
    PartId stem = out.register_part("Furrowed stems", "tree.trunk");
    PartId branch = out.register_part("Arching branches", "tree.branch");
    PartId twig = out.register_part("Whip twigs", "tree.twig");
    PartId foliage = out.register_part("Scale-leaf sprays", "tree.foliage");
    PartId flower = out.register_part("Pink plumes", "tree.flower");
    PartId soil_part = out.register_part("Saline silt", "ground.soil");
    PartId litter = out.register_part("Salty duff", "ground.litter");
    PartId grass_part = out.register_part("Inland saltgrass", "ground.grass");
    MaterialId bark, red_bark, dead_wood, fissure, scale_leaf, fresh_leaf, turned_leaf, petal, spent, silt, duff;
    float height, spread, slope, leaf_cover, autumn, prevailing;
    std::array<uint32_t, spray_variants> sprays{};
    std::array<uint32_t, plume_variants> plumes{};
    CurveSet whips, dead_whips, furrows;

    Saltcedar(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(3.95f, 4.65f) * (.74f + .4f * env.age)), 1.2f, 8);
        spread = clampf(params.get_float("spread", height * r.range(.92f, 1.08f)), 1.2f, 9);
        prevailing = r.uniform() * kTwoPi;
        slope = 1.2f;
        leaf_cover = smoothstep(.1f, .28f, env.season) * (1 - .95f * smoothstep(.84f, .98f, env.season));
        leaf_cover *= 1 - .93f * env.burn_severity;
        autumn = smoothstep(.68f, .86f, env.season);
        materials();
        frame.name = "Tamarix ramosissima";
        whips = strands("Purple-red whips", red_bark, twig, Type::RoundBSpline);
        dead_whips = strands("Dead whips", dead_wood, twig, Type::RoundBSpline);
        furrows = strands("Bark furrows", fissure, stem, Type::FlatLinear);
        auto& h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 3;
        h.slope_deg = slope;
        h.relief_amplitude = 0;
        h.scatter_grass = false;
        h.preferred_target_z = .47f * height;
        h.preferred_camera_dist = 1.4f * height;
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto opaque = [&](B base, const char* name, Vec3 color, float nir, float rough, float bump, float scale) {
            auto m = lib.get(mat_id(base));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
            m.roughness = rough;
            m.bump_strength = bump;
            m.bump_scale = scale;
            m.weathering_tint = color * .65f;
            return m;
        };
        auto wood = opaque(B::PonderosaBarkOuter, "Saltcedar furrowed bark", {.108f, .061f, .043f}, .21f, .9f, .62f, 38);
        wood.density_kg_m3 = 740;
        bark = lib.register_material(wood);
        red_bark = lib.register_material(
            opaque(B::PonderosaBarkOuter, "Saltcedar red shoot", {.128f, .046f, .032f}, .27f, .6f, .1f, 140));
        dead_wood = lib.register_material(
            opaque(B::WeatheredTimber, "Dead saltcedar", {.196f, .168f, .143f}, .31f, .9f, .22f, 90));
        fissure = lib.register_material(
            opaque(B::PonderosaBarkFissure, "Saltcedar bark cleft", {.034f, .019f, .013f}, .08f, .96f, .1f, 90));

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        auto tissue = [&](const char* name, Vec3 color, float nir, Vec3 through, float nir_through) {
            auto m = leaf;
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
            m.transmittance = Spectrum12::from_rgb_and_nir(through, nir_through);
            m.roughness = .6f;
            m.coat_weight = .08f;
            m.coat_roughness = .4f;
            m.weathering_tint = color * .8f;
            return lib.register_material(m);
        };
        // Salt glands frost the scales, muting the green toward blue-grey.
        Vec3 gold{.31f, .185f, .048f};
        scale_leaf = tissue("Tamarix scale leaves", lerp({.071f, .107f, .066f}, gold, .7f * autumn), .44f,
                            lerp({.034f, .061f, .026f}, gold * .5f, .7f * autumn), .27f);
        fresh_leaf = tissue("Tamarix young scales", lerp({.104f, .144f, .078f}, gold, .6f * autumn), .48f,
                            lerp({.054f, .088f, .032f}, gold * .5f, .6f * autumn), .3f);
        turned_leaf = tissue("Tamarix rusted scales", {.235f, .118f, .046f}, .4f, {.1f, .045f, .013f}, .22f);
        petal = tissue("Tamarix florets", {.54f, .315f, .35f}, .62f, {.3f, .165f, .19f}, .3f);
        spent = tissue("Tamarix spent racemes", {.335f, .215f, .165f}, .46f, {.14f, .08f, .055f}, .24f);

        silt = lib.register_material(
            opaque(B::GravelRoad, "Salt-crusted silt", {.205f, .168f, .126f}, .27f, .93f, .2f, 150));
        duff = lib.register_material(
            opaque(B::PonderosaNeedleDry, "Saltcedar duff", {.138f, .078f, .046f}, .25f, .92f, .05f, 260));
    }

    // -- Ground ---------------------------------------------------------

    float plane(float x, float y) const { return std::tan(deg_to_rad(slope)) * (.8f * x + .6f * y); }
    float apron() const { return .5f * spread + .8f; }

    // Desiccation polygons, returned as distance into the nearest crack.
    float crack(Vec3 p) const {
        Vec3 q = p + Vec3{fbm(p * 3, 3), fbm(p * 3 + Vec3(7), 3), 0} * .07f;
        Vec2 cell = worley_noise(Vec3{q.x * 6.4f, q.y * 6.4f, 2.5f});
        float width = .5f + .5f * smoothstep(-.2f, .3f, fbm(p * .9f + Vec3(14), 3));
        return 1 - smoothstep(.02f, .13f * width, cell.y - cell.x);
    }

    float edge(Vec3 p) const { return length(Vec2{p.x, p.y}) / apron() + .3f * fbm(p * .85f + Vec3(6), 4); }

    float duff_cover(Vec3 p) const {
        float d = length(Vec2{p.x, p.y}) / (.5f * spread);
        return 1 - smoothstep(.34f, .86f, d + .55f * fbm(p * 1.4f + Vec3(3), 4));
    }

    float silt_height(float x, float y) const {
        Vec3 p{x, y, 0};
        float inside = 1 - smoothstep(.6f, .98f, edge(p));
        float hummock = .13f * std::exp(-dot(p, p) / .75f);
        float lumps = .038f * fbm(p * 1.3f, 5) + .004f * gradient_noise(p * 13);
        float cracks = .011f * crack(p) * (1 - duff_cover(p));
        return plane(x, y) + inside * (.03f + hummock + lumps - cracks) - .026f * (1 - inside);
    }

    Vec3 on_silt(Vec3 p) const { return {p.x, p.y, std::max(plane(p.x, p.y), silt_height(p.x, p.y))}; }

    void silt_sheet() {
        Mesh m;
        m.name = "Riparian silt";
        m.default_material = silt;
        m.default_part = soil_part;
        float e = apron() + .3f;
        int n = std::min(320, int(2 * e / .021f));
        std::vector<int> ids(size_t(n + 1) * (n + 1), -1);
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p{-e + 2 * e * i / n, -e + 2 * e * j / n, 0};
                p.z = silt_height(p.x, p.y);
                if (p.z < plane(p.x, p.y) - .022f)
                    continue;
                Vec3 q{p.x, p.y, 0};
                ids[size_t(j) * (n + 1) + i] = int(m.positions.size());
                float cover = duff_cover(q);
                float salt = smoothstep(.02f, .36f, fbm(q * 1.7f + Vec3(19), 5)) * (1 - cover);
                Vec3 c = lerp({.198f, .162f, .122f}, {.375f, .345f, .3f}, .72f * salt);
                c *= 1 - .52f * crack(q) * (1 - cover);
                c = lerp(c, {.108f, .066f, .043f}, .85f * cover);
                c = lerp(c, {.182f, .159f, .131f}, smoothstep(.62f, .94f, edge(q)));
                m.vertex_albedo.emplace_back(c, c.x * 1.25f);
                SurfaceAttrs a;
                a.color_jitter = clampf(.7f * gradient_noise(q * 8), -1, 1);
                a.moisture = .4f * smoothstep(.4f, 1, env.moisture);
                m.attrs.push_back(a);
                m.positions.push_back(p);
            }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                size_t k = size_t(j) * (n + 1) + i;
                int a = ids[k], b = ids[k + 1], d = ids[k + n + 1], c = ids[k + n + 2];
                if (a < 0 || b < 0 || c < 0 || d < 0)
                    continue;
                for (int v : {a, b, c, a, c, d})
                    m.indices.push_back(uint32_t(v));
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    // -- Feathery prototypes --------------------------------------------

    // Overlapping scales read as a slightly beaded thread. Alternate the
    // radius along each branchlet and leave a free tip.
    void thread(CurveSet& set, Rng& r, Vec3 p, Vec3 dir, float len, float width, float tint) const {
        constexpr int steps = 5;
        std::vector<Vec3> pts;
        std::vector<float> radii;
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            pts.push_back(p);
            radii.push_back(width * (1 - .72f * t * t) * (i % 2 ? 1.16f : .86f));
            dir = normalize(dir + Vec3{-.11f, 0, .05f} + r.unit_sphere() * .1f);
            p += dir * (len / steps);
        }
        set.add_strand(pts, radii, tint);
    }

    // One leafy branchlet: a sagging axis with three-dimensional plumose
    // side shoots, densest beyond the middle.
    void spray_library() {
        for (int v = 0; v < spray_variants; ++v) {
            Seed key = seed.child("spray", v);
            Rng r(key);
            Prototype p;
            p.name = "Feathery spray " + std::to_string(v);
            auto wood = strands("Spray axis", red_bark, twig, Type::RoundBSpline);
            auto mature = strands("Mature scales", scale_leaf, foliage, Type::FlatLinear);
            auto young = strands("Young scales", fresh_leaf, foliage, Type::FlatLinear);
            auto rusty = strands("Rusted scales", turned_leaf, foliage, Type::FlatLinear);
            float len = r.range(.27f, .41f);
            float sag = r.range(.2f, .46f);
            float sway = r.range(-.1f, .1f);
            auto axis_at = [&](float t) {
                return Vec3{-sag * len * t * t, sway * len * std::sin(3 * t), len * t * (1 - .3f * sag * t)};
            };
            std::vector<Vec3> pts;
            std::vector<float> radii;
            for (int i = 0; i <= 7; ++i) {
                pts.push_back(axis_at(i / 7.f));
                radii.push_back(lerpf(.0014f, .0005f, i / 7.f));
            }
            wood.add_strand(pts, radii);
            int side_shoots = int(len / .0088f);
            for (int i = 0; i < side_shoots; ++i) {
                Rng b(key.child("side", i));
                float t = .05f + .94f * (i + b.uniform()) / side_shoots;
                Vec3 foot = axis_at(t);
                Vec3 along = normalize(axis_at(t + .02f) - foot);
                Vec3 side = Basis::from_normal(along).to_world(radial(golden * i));
                float forward = b.range(.75f, 1.25f);
                Vec3 dir = normalize(along * forward + side * b.range(.55f, .95f));
                float size = lerpf(.105f, .035f, t) * b.range(.6f, 1.2f);
                bool present = b.chance(leaf_cover);
                float tint = b.range(-.75f, .6f);
                float pick = b.uniform() + .24f * t;
                if (!present) {
                    if (b.chance(.35f))
                        wood.add_strand({foot, foot + dir * (size * .5f), foot + dir * size}, {.0005f, .0004f, .0002f});
                    continue;
                }
                auto& set = pick < .05f + .3f * autumn ? rusty : pick < .74f ? mature : young;
                thread(set, b, foot, dir, size, .00078f, tint);
                int fine = std::max(3, int(size / .0078f));
                for (int k = 0; k < fine; ++k) {
                    float u = .12f + .8f * (k + b.uniform()) / fine;
                    Vec3 node = foot + dir * (size * u) + Vec3{-.3f * size * u * u, 0, 0} * .4f;
                    Vec3 off = Basis::from_normal(dir).to_world(radial(golden * k + i));
                    float ahead = b.range(.8f, 1.3f);
                    Vec3 aim = normalize(dir * ahead + off * b.range(.5f, .95f));
                    float reach = size * b.range(.2f, .46f) * (1.1f - .5f * u);
                    float shade = clampf(tint + b.range(-.35f, .35f), -1, 1);
                    Vec3 mid = node + aim * (reach * .5f);
                    Vec3 tip = node + aim * reach + Vec3{-.12f * reach, 0, 0};
                    set.add_strand({node, mid, tip}, {.00058f, .00066f, .0002f}, shade);
                }
            }
            for (auto* c : {&wood, &mature, &young, &rusty})
                if (!c->empty())
                    p.curves.push_back(std::move(*c));
            sprays[v] = out.add_prototype(std::move(p));
            out.instances.push_back({sprays[v], {}, {}});
        }
    }

    // Terminal panicle of slender racemes, each packed with 2 mm florets.
    void plume_library() {
        float bloom = smoothstep(.27f, .4f, env.season);
        float faded = smoothstep(.6f, .82f, env.season);
        for (int v = 0; v < plume_variants; ++v) {
            Seed key = seed.child("plume", v);
            Rng r(key);
            Prototype p;
            p.name = "Pink panicle " + std::to_string(v);
            auto wood = strands("Panicle axis", red_bark, twig, Type::RoundBSpline);
            auto open = strands("Open florets", petal, flower, Type::FlatLinear);
            auto old = strands("Spent florets", spent, flower, Type::FlatLinear);
            float len = r.range(.13f, .23f);
            float sag = r.range(.2f, .6f);
            auto axis_at = [&](float t) { return Vec3{-sag * len * t * t, 0, len * t}; };
            wood.add_strand({axis_at(0), axis_at(.35f), axis_at(.7f), axis_at(1)}, {.001f, .0008f, .0006f, .0004f});
            int racemes = r.range_int(26, 38);
            for (int i = 0; i < racemes; ++i) {
                Rng b(key.child("raceme", i));
                float t = .04f + .96f * (i + b.uniform()) / racemes;
                Vec3 foot = axis_at(t);
                Vec3 side = radial(golden * i);
                float rise = b.range(.6f, 1.2f);
                Vec3 dir = normalize(up * rise + side * b.range(.45f, 1));
                float size = lerpf(.052f, .026f, t) * b.range(.7f, 1.2f);
                float curve = b.range(-.35f, .1f);
                auto point = [&](float u) { return foot + dir * (size * u) + Vec3{curve * size * u * u, 0, 0}; };
                wood.add_strand({foot, point(.5f), point(1)}, {.0004f, .0003f, .0002f});
                bool withered = b.chance(.17f + .8f * faded);
                bool present = b.chance(bloom * (1 - env.burn_severity));
                float tint = b.range(-.7f, .7f);
                if (!present)
                    continue;
                int florets = int(size / .00105f);
                for (int k = 0; k < florets; ++k) {
                    float u = .06f + .94f * float(k) / florets;
                    Vec3 q = point(u);
                    Vec3 d = Basis::from_normal(dir).to_world(radial(golden * k));
                    float w = .0014f * (1 - .5f * u) * (withered ? .7f : 1);
                    Vec3 tip = q + d * (.0023f * (1 - .3f * u)) + dir * .0011f;
                    (withered ? old : open)
                        .add_strand({q, tip}, {w * .7f, w}, clampf(tint + b.range(-.4f, .4f), -1, 1));
                }
            }
            for (auto* c : {&wood, &open, &old})
                if (!c->empty())
                    p.curves.push_back(std::move(*c));
            plumes[v] = out.add_prototype(std::move(p));
            out.instances.push_back({plumes[v], {}, {}});
        }
    }

    InstanceGroup& group(uint32_t id) {
        return *std::find_if(out.instances.begin(), out.instances.end(),
                             [&](const auto& g) { return g.prototype_index == id; });
    }

    // -- Woody frame ----------------------------------------------------

    void whip(Seed key, Vec3 p, Vec3 dir, float len, float width, bool dead) {
        Rng r(key);
        constexpr int steps = 9;
        std::vector<Vec3> pts{p};
        std::vector<float> radii{width};
        float droop = r.range(.06f, .2f) + .2f * env.snow_load;
        float turn = r.uniform() * kTwoPi;
        for (int i = 1; i <= steps; ++i) {
            float t = float(i) / steps;
            dir = normalize(dir + r.unit_sphere() * .1f - up * (droop * (.35f + t)) +
                            radial(prevailing) * (.03f + .08f * env.wind_damage));
            p += dir * (len / steps);
            // Skirting shoots come to rest on the ground.
            p.z = std::max(p.z, plane(p.x, p.y) + .12f);
            pts.push_back(p);
            radii.push_back(lerpf(width, .0009f, t));
            Vec3 side = Basis::from_normal(dir).to_world(radial(turn + golden * i));
            if (dead) {
                Vec3 tip = p + normalize(dir + side * .9f) * (len * r.range(.08f, .22f));
                dead_whips.add_strand({p, lerp(p, tip, .5f), tip}, {.0012f, .0009f, .0003f});
                continue;
            }
            int count = i > 1 ? (r.chance(.3f) ? 2 : 1) : 0;
            for (int k = 0; k < count; ++k) {
                Vec3 off = k ? -side : side;
                Vec3 aim = dir * r.range(.6f, 1.2f);
                aim += off * r.range(.45f, .9f);
                aim = normalize(aim + up * r.range(-.2f, .3f));
                spray(r, p, aim);
            }
        }
        (dead ? dead_whips : whips).add_strand(pts, radii, r.range(-.8f, .8f));
        if (dead)
            return;
        spray(r, p, dir);
        // Panicles terminate the current season's shoots in full light.
        float light = saturate(1.35f * p.z / height - .32f);
        int heads = r.chance(.1f + 1.1f * light) ? r.range_int(2, 6) : 0;
        for (int k = 0; k < heads; ++k) {
            float t = 1 - .1f * k;
            Vec3 at = pts[size_t(std::lround(t * steps))];
            Vec3 aim = normalize(dir + r.unit_sphere() * .55f + up * .5f);
            int kind = r.range_int(0, plume_variants - 1);
            float yaw = r.range(-.8f, .8f);
            float scale = r.range(.95f, 1.5f);
            float shade = r.range(.82f, 1.12f);
            float pale = r.range(.95f, 1.16f);
            InstanceState st;
            st.instance_id = uint32_t(r.next_u64());
            st.tint_scale = Vec3{shade, shade * pale, shade * pale};
            group(plumes[kind]).add(hang(at, aim, yaw, scale), st);
        }
    }

    void spray(Rng& r, Vec3 p, Vec3 dir) {
        int kind = r.range_int(0, spray_variants - 1);
        float yaw = r.range(-.7f, .7f);
        float scale = r.range(.72f, 1.16f);
        float high = saturate(p.z / height);
        float light = r.range(.8f, 1.16f) * lerpf(.86f, 1.08f, high);
        float cool = r.range(.92f, 1.16f);
        InstanceState st;
        st.instance_id = uint32_t(r.next_u64());
        st.tint_scale = Vec3{light * (1.96f - cool), light, light * cool};
        group(sprays[kind]).add(hang(p, dir, yaw, scale), st);
    }

    int add(int parent, Vec3 p, float radius, uint8_t order, bool dead) {
        TubeGraph::Node n;
        n.pos = p;
        n.radius = radius;
        n.parent = parent;
        n.material = dead ? dead_wood : order == 1 ? bark : red_bark;
        n.part = order == 1 ? stem : branch;
        n.order = order;
        n.age = env.age;
        return frame.add_node(n);
    }

    void bough(Seed key, int parent, Vec3 dir, float len, float width, bool dead) {
        Rng r(key);
        Vec3 p = frame.nodes[parent].pos;
        int steps = std::max(5, int(len / .15f));
        Vec3 plane = Basis::from_normal(dir).to_world(radial(r.uniform() * kTwoPi));
        float phase = r.uniform() * kTwoPi;
        float weep = r.range(.025f, .095f) + .12f * env.snow_load;
        float turn = r.uniform() * kTwoPi;
        for (int i = 1; i <= steps; ++i) {
            float t = float(i) / steps;
            Vec3 bend = plane * (.12f * std::sin(5 * t + phase)) + r.unit_sphere() * .09f;
            dir = normalize(dir + bend - up * (weep * t * 1.7f));
            p += dir * (len / steps);
            float radius = std::max(.0032f, width * (1 - .8f * t));
            parent = add(parent, p, radius, 2, dead);
            if (t < .2f)
                continue;
            for (int k = 0; k < 2; ++k) {
                Vec3 side = Basis::from_normal(dir).to_world(radial(turn + golden * (2 * i + k)));
                float forward = r.range(.6f, 1.15f);
                Vec3 aim = normalize(dir * forward + side + up * r.range(.1f, .55f));
                float size = r.range(.34f, .72f) * (height / 4.5f);
                bool dying = dead || r.chance(.05f + .07f * env.weathering);
                bool grown = r.chance(.68f);
                if (grown)
                    whip(key.child("whip", 2 * i + k), p, aim, size, std::min(.0036f, radius * .7f), dying);
            }
        }
        whip(key.child("tip"), p, dir, r.range(.4f, .7f) * height / 4.5f, .0034f, dead);
    }

    void stems() {
        Rng r(seed.child("crown"));
        int count = r.range_int(8, 10);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("stem", i);
            Rng s(key);
            float a = golden * i + s.range(-.35f, .35f);
            float outer = std::sqrt((i + .35f) / count);
            Vec3 base = on_silt(radial(a) * (.06f + .2f * outer));
            float girth = s.range(.036f, .06f) * (height / 4.5f) * (.6f + .6f * env.age) * (1.1f - .25f * outer);
            float len = height * lerpf(1.02f, .97f, outer) * s.range(.88f, 1.04f);
            bool dead = i == count - 1 && env.age > .4f;
            bool snapped = s.chance(.7f * env.wind_damage);
            int node = add(-1, base - up * .3f, girth * 1.9f, 1, false);
            node = add(node, base - up * .02f, girth * 1.5f, 1, false);
            // Leaning stems straighten in the lower half, then bow outward.
            Vec3 dir = normalize(up + radial(a) * (outer * s.range(.44f, .74f)) + radial(prevailing) * .07f);
            Vec3 plane = Basis::from_normal(dir).to_world(radial(s.uniform() * kTwoPi));
            float phase = s.uniform() * kTwoPi;
            float turn = s.uniform() * kTwoPi;
            Vec3 p = base;
            constexpr int steps = 21;
            int last = snapped ? s.range_int(7, 14) : steps;
            int first = node + 1;
            for (int j = 1; j <= last; ++j) {
                float t = float(j) / steps;
                Vec3 bend = plane * (.105f * std::sin(6.6f * t + phase)) + s.unit_sphere() * .075f;
                dir = normalize(dir + bend + up * (.062f * (1 - .9f * t)) + radial(a) * (.016f * t));
                p += dir * (len / steps);
                float knot = 1 + (s.chance(.24f) ? s.range(.04f, .13f) : 0);
                float radius = std::max(.0045f, girth * (1 - .87f * std::pow(t, .85f)) * knot);
                node = add(node, p, radius, 1, dead || (snapped && j + 2 > last));
                if (t < .3f)
                    continue;
                int laterals = s.chance(.34f) ? 2 : 1;
                for (int k = 0; k < laterals; ++k) {
                    Vec3 side = Basis::from_normal(dir).to_world(radial(turn + golden * j + kPi * k));
                    float forward = s.range(.65f, 1.15f);
                    Vec3 aim = normalize(dir * forward + side + up * s.range(0, .4f));
                    float size = spread * lerpf(.3f, .13f, t) * s.range(.72f, 1.2f);
                    bool dying = dead || s.chance(.07f + .3f * smoothstep(.4f, .2f, t));
                    bough(key.child("bough", 2 * j + k), node, aim, size, radius * s.range(.34f, .52f), dying);
                }
            }
            if (!snapped)
                whip(key.child("tip"), p, dir, .5f * height / 4.5f, .004f, dead);
            if (!dead)
                cleft(key.child("cleft"), first, last);
        }
    }

    // Long braided clefts run up the older bark. They follow the stem's own
    // nodes at a slight spiral, just proud of the displaced mesh.
    void cleft(Seed key, int first, int count) {
        int usable = std::min(count, 13);
        for (int k = 0; k < 40; ++k) {
            Rng r(key.child("line", k));
            int from = r.range_int(0, std::max(0, usable - 4));
            int span = r.range_int(2, 4);
            float angle = r.uniform() * kTwoPi;
            float drift = r.range(-.5f, .5f);
            std::vector<Vec3> pts;
            std::vector<float> widths;
            int samples = span * 7;
            for (int s = 0; s <= samples; ++s) {
                float x = from + float(s) / 7;
                int i = std::min(int(x), count - 2);
                const auto &a = frame.nodes[first + i], &b = frame.nodes[first + i + 1];
                float t = x - i;
                Vec3 dir = normalize(b.pos - a.pos);
                Vec3 ref = normalize(Vec3{1, 0, 0} - dir * dir.x);
                float phi = angle + drift * float(s) / 7 + .2f * gradient_noise({x * 3.1f, angle * 5, float(k)});
                Vec3 d = ref * std::cos(phi) + cross(dir, ref) * std::sin(phi);
                float smooth = t * t * (3 - 2 * t);
                float radius = lerpf(a.radius, b.radius, t);
                pts.push_back(lerp(a.pos, b.pos, smooth * .5f + t * .5f) + d * (radius * .985f));
                float w = radius * .03f * std::sin(kPi * (s + .5f) / (samples + 1));
                widths.push_back(w * (.5f + r.uniform()));
            }
            furrows.add_strand(pts, widths, r.range(-.6f, .4f));
        }
    }

    void shrub() {
        stems();
        TubeMeshOptions o;
        o.radial_segments_base = 30;
        o.radial_segments_min = 5;
        o.subdivisions_per_segment = 3;
        o.bark_ridge_depth = .26f;
        o.bark_ridge_freq = 9;
        o.bark_vertical_scale = .17f;
        o.branch_collar = .16f;
        Mesh m = geom_ops::mesh_tube_graph(frame, o, seed.child("bark"));
        m.name = "Saltcedar frame";
        m.uvs.clear();
        m.tangents.clear();
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            m.attrs[i].color_jitter = clampf(1.6f * fbm(p * Vec3{17, 17, 5}, 3), -1, 1);
            m.attrs[i].wear = .35f * env.weathering * (1 - smoothstep(0, .35f, p.z));
        }
        out.meshes.push_back(std::move(m));
        for (auto* c : {&whips, &dead_whips, &furrows})
            if (!c->empty())
                out.curves.push_back(std::move(*c));
    }

    // -- Litter ---------------------------------------------------------

    void floor_litter() {
        Prototype cast;
        cast.name = "Scale duff";
        auto scales = strands("Shed branchlets", duff, litter, Type::FlatLinear);
        auto sticks = strands("Shed whips", dead_wood, litter, Type::RoundBSpline);
        for (int i = 0; i < 210; ++i) {
            Rng r(seed.child("cast", i));
            Vec2 d = r.disk() * .2f;
            Vec3 p{d.x, d.y, .002f + .006f * r.uniform()};
            Vec3 axis = radial(r.uniform() * kTwoPi);
            axis *= r.range(.012f, .05f);
            Vec3 kink = cross(up, axis) * r.range(-.35f, .35f);
            kink.z += r.range(0, .007f);
            scales.add_strand({p, p + axis * .5f + kink, p + axis}, {.0011f, .0009f, .0003f}, r.range(-.9f, .9f));
        }
        for (int i = 0; i < 7; ++i) {
            Rng r(seed.child("stick", i));
            Vec2 d = r.disk() * .16f;
            Vec3 p{d.x, d.y, .005f};
            Vec3 axis = radial(r.uniform() * kTwoPi);
            axis *= r.range(.05f, .2f);
            Vec3 kink = cross(up, axis) * r.range(-.15f, .15f) + up * .005f;
            sticks.add_strand({p, p + axis * .5f + kink, p + axis}, {.0019f, .0016f, .0007f}, r.range(-.8f, .8f));
        }
        cast.curves.push_back(std::move(scales));
        cast.curves.push_back(std::move(sticks));
        InstanceGroup drift{out.add_prototype(std::move(cast)), {}, {}};
        for (int i = 0; i < 520; ++i) {
            Rng r(seed.child("duff", i));
            Vec2 d = r.disk();
            Vec3 p{d.x * .5f * spread, d.y * .5f * spread, 0};
            float yaw = r.uniform() * kTwoPi;
            float scale = r.range(.75f, 1.2f);
            float shade = r.range(.55f, 1.15f);
            bool kept = r.chance(duff_cover(p) + .04f);
            if (!kept)
                continue;
            InstanceState st;
            st.tint_scale = Vec3(shade);
            p = on_silt(p);
            Vec3 x = radial(yaw) * scale;
            drift.add(Mat4::from_basis(x, cross(up, x), up * scale, p), st);
        }
        out.instances.push_back(std::move(drift));

        auto live = strands("Saltgrass", mat_id(B::LiveGrass), grass_part, Type::FlatLinear);
        auto dry = strands("Cured saltgrass", mat_id(B::DryGrass), grass_part, Type::FlatLinear);
        for (int i = 0; i < 70; ++i) {
            Seed key = seed.child("saltgrass", i);
            Rng r(key);
            float a = r.uniform() * kTwoPi;
            Vec3 base = radial(a) * (apron() * r.range(.42f, .97f));
            float size = r.range(.06f, .19f);
            int count = r.range_int(20, 60);
            for (int j = 0; j < count; ++j) {
                Rng b(key.child("blade", j));
                Vec2 d = b.disk();
                Vec3 splay{d.x, d.y, 0};
                Vec3 p = on_silt(base + splay * (.75f * size)) - up * .006f;
                float tall = size * b.range(.5f, 1.15f);
                float w = b.range(.0008f, .0015f);
                Vec3 lean = splay * (.5f * tall) + radial(prevailing) * (.12f * tall);
                bool cured = b.chance(.5f + .45f * autumn);
                (cured ? dry : live)
                    .add_strand({p, p + lean * .4f + up * (.6f * tall), p + lean + up * tall}, {w, w * .8f, .0001f},
                                b.range(-.85f, .7f));
            }
        }
        out.curves.push_back(std::move(live));
        out.curves.push_back(std::move(dry));
    }

    void grow() {
        spray_library();
        plume_library();
        silt_sheet();
        shrub();
        floor_litter();
        AttrBakeOptions o;
        o.ao_radius = .12f;
        geom_ops::populate_surface_attrs(out, o);
        double volume = 0;
        for (const auto& n : frame.nodes)
            if (n.parent >= 0)
                volume += kPi * n.radius * n.radius * length(n.pos - frame.nodes[n.parent].pos);
        out.estimated_mass_kg = volume * 1020 + 9;
        out.skeletons.push_back(std::move(frame));
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "tamarisk_saltcedar";
    out.category = "vegetation.shrub";
    Saltcedar(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("tamarisk_saltcedar", "vegetation.shrub",
                    "Saltcedar (Tamarix ramosissima) in bloom on cracked, salt-crusted riparian silt", generate)
