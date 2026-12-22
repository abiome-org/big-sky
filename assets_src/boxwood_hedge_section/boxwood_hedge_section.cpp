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
constexpr int sprig_variants = 12;
constexpr int flush_variants = 4;
constexpr int chip_variants = 8;
constexpr int shed_variants = 4;
constexpr int sett_variants = 6;
constexpr int grit_variants = 6;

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

// CurveSet pads each endpoint once. Repeat it here too so a uniform cubic
// B-spline passes through the attachment points exactly.
void shoot(CurveSet& c, Vec3 a, Vec3 mid, Vec3 b, float width, float tip, float tint = 0) {
    c.add_strand({a, a, mid, b, b}, {width, width, (width + tip) * .5f, tip, tip}, tint);
}

void quad(Mesh& m, uint32_t a, uint32_t b, uint32_t c, uint32_t d, MaterialId mat) {
    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
    m.face_materials.insert(m.face_materials.end(), {mat, mat});
}

// Buxus blades are elliptic with a notched apex. The lamina bulges between a
// sunken midrib and the revolute margin, which gives each one a broken glint.
void blade(Mesh& m, Seed seed, Vec3 base, Vec3 axis, Vec3 side, float len, MaterialId mat, bool shed = false) {
    Rng r(seed);
    Vec3 normal = cross(axis, side);
    float width = len * r.range(.21f, .275f);
    float cup = shed ? r.range(.1f, .5f) : r.range(-.22f, -.06f);
    float arch = shed ? r.range(-.05f, .2f) : r.range(-.2f, .06f);
    float tint = r.range(-.8f, .8f);
    constexpr int rows = 7;
    for (int i = 0; i <= rows; ++i) {
        float t = float(i) / rows;
        float span = std::pow(std::max(.0012f, std::sin(kPi * std::pow(t, .88f))), .62f);
        for (int j = -2; j <= 2; ++j) {
            float u = j * .5f, v = std::abs(u);
            float notch = i == rows ? -.035f * (1 - v) : 0;
            float bulge = v == .5f ? .035f : v == 0 ? -.012f : 0;
            float along = t + notch;
            float lift = arch * t * t + span * (cup * v * v * .5f + bulge);
            m.positions.push_back(base + axis * (along * len) + side * (u * span * width) + normal * (lift * len));
            SurfaceAttrs a;
            a.sky_exposure = .7f;
            a.ao = .9f;
            a.color_jitter = clampf(tint + (v == 0 ? .5f : 0) + .15f * t, -1, 1);
            m.attrs.push_back(a);
            m.uvs.push_back({.5f + .5f * u, .25f + .5f * t});
            if (i && j > -2) {
                uint32_t k = uint32_t(m.positions.size()) - 1;
                quad(m, k - 6, k - 1, k, k - 5, mat);
            }
        }
    }
}

struct Hedge {
    AssetGeometry& out;
    const EnvState& env;
    Seed seed;
    PartId stems = out.register_part("Woody interior framework", "shrub.branch");
    PartId twigs = out.register_part("Fine interior twigs", "shrub.twig");
    PartId leaves = out.register_part("Clipped evergreen foliage", "shrub.foliage");
    PartId flush = out.register_part("Unclipped new growth", "shrub.foliage");
    PartId bed = out.register_part("Bark mulch bed", "ground.mulch");
    PartId litter = out.register_part("Clippings and shed leaves", "ground.litter");
    PartId kerb = out.register_part("Granite sett edging", "hardscape.edging");
    PartId path = out.register_part("Gravel walk", "ground.gravel");
    PartId weeds = out.register_part("Joint grass", "ground.grass");
    std::array<MaterialId, 5> greens;
    MaterialId young, tan_leaf, bark, twig, mulch, compost, granite, grit;
    Vec3 half;
    float height, density;
    TubeGraph frame;
    int sprigs = 0, shoots = 0, chips = 0, sheds = 0, setts = 0, stones = 0;

    Hedge(AssetGeometry& out, const EnvState& env, Seed seed, const AssetParams& params)
        : out(out), env(env), seed(seed) {
        float maturity = .8f + .31f * env.age;
        half.x = .5f * clampf(params.get_float("length", 4), .8f, 12);
        half.y = .5f * clampf(params.get_float("width", 1.1f * maturity), .35f, 2.4f);
        height = clampf(params.get_float("height", 1.3f * maturity), .35f, 2.6f);
        density = clampf(params.get_float("density", 1), .2f, 1.8f);
        half.z = .5f * height;
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        // Hard winters bronze the outer cuticle; soft new growth is confined
        // to the spring flush and a weaker second flush in late summer.
        float winter = 1 - smoothstep(.06f, .2f, env.season) + smoothstep(.88f, 1, env.season);
        Spectrum12 cuticle{{.030f, .033f, .037f, .062f, .092f, .058f, .040f, .031f, .205f, .430f, .468f, .425f}};
        Spectrum12 backlit{{.001f, .002f, .005f, .042f, .074f, .032f, .014f, .003f, .165f, .290f, .305f, .280f}};
        for (int i = 0; i < int(greens.size()); ++i) {
            auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
            leaf.name = "Boxwood lamina " + std::to_string(i);
            float tone = .80f + .125f * i;
            auto bronze = Spectrum12::from_rgb_and_nir({.098f, .062f, .021f}, .41f);
            for (int k = 0; k < Spectrum12::kBands; ++k) {
                bool visible = k < 8;
                float v = cuticle.v[k] * (visible ? tone : 1);
                leaf.reflectance.v[k] = lerpf(v, bronze.v[k], winter * (.16f + .09f * i));
                leaf.transmittance.v[k] = backlit.v[k] * (visible ? tone : 1);
            }
            leaf.weathering_tint = {.052f, .070f, .025f};
            leaf.roughness = .33f;
            leaf.coat_weight = .34f;
            leaf.coat_roughness = .24f;
            leaf.bump_scale = 420;
            leaf.bump_strength = .03f;
            leaf.combustibility = .42f;
            greens[i] = lib.register_material(leaf);
        }
        auto soft = lib.get(greens[2]);
        soft.name = "Boxwood new growth";
        soft.reflectance = Spectrum12::from_rgb_and_nir({.112f, .205f, .034f}, .51f);
        soft.transmittance = Spectrum12::from_rgb_and_nir({.105f, .215f, .022f}, .40f);
        soft.weathering_tint = {.11f, .17f, .04f};
        young = lib.register_material(soft);
        auto dead = lib.get(mat_id(B::PonderosaNeedleDry));
        dead.name = "Shed boxwood leaves";
        dead.reflectance = Spectrum12::from_rgb_and_nir({.33f, .215f, .085f}, .43f);
        tan_leaf = lib.register_material(dead);

        auto wood = [&](const char* name, Vec3 rgb, float nir, float scale, float bump, MicroDetailType detail) {
            auto m = lib.get(mat_id(B::PonderosaBarkFissure));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.weathering_tint = rgb * Vec3{.55f, .6f, .5f};
            m.bump_scale = scale;
            m.bump_strength = bump;
            m.micro_detail = detail;
            m.roughness = .88f;
            m.density_kg_m3 = 920;
            m.combustibility = .5f;
            return lib.register_material(m);
        };
        bark = wood("Corky boxwood bark", {.205f, .158f, .098f}, .33f, 75, .5f, MicroDetailType::BarkFissure);
        twig = wood("Four-angled boxwood twig", {.155f, .142f, .066f}, .35f, 90, .2f, MicroDetailType::WoodGrain);
        mulch = wood("Shredded bark mulch", {.048f, .027f, .016f}, .12f, 95, .55f, MicroDetailType::WoodGrain);
        auto fines = lib.get(mat_id(B::PineDuffLitter));
        fines.name = "Composted mulch fines";
        fines.reflectance = Spectrum12::from_rgb_and_nir({.036f, .022f, .013f}, .085f);
        fines.weathering_tint = {.026f, .019f, .012f};
        fines.bump_scale = 60;
        compost = lib.register_material(fines);
        auto stone = lib.get(mat_id(B::SierraGraniteMossy));
        stone.name = "Weathered granite setts";
        stone.reflectance = Spectrum12::from_rgb_and_nir({.185f, .175f, .155f}, .24f);
        granite = lib.register_material(stone);
        auto pea = lib.get(mat_id(B::GravelRoad));
        pea.name = "Buff path gravel";
        pea.reflectance = Spectrum12::from_rgb_and_nir({.235f, .198f, .152f}, .27f);
        pea.weathering_tint = {.13f, .11f, .08f};
        grit = lib.register_material(pea);
    }

    int prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return int(id);
    }

    void leafy(Mesh& m, CurveSet& wood, Seed key, Vec3 a, Vec3 b, int pairs, float size, MaterialId fixed) {
        Vec3 axis = normalize(b - a);
        Basis f = Basis::from_normal(axis);
        Vec3 sag = f.tangent * (length(b - a) * .06f);
        shoot(wood, a, (a + b) * .5f + sag, b, .00105f, .00062f);
        for (int i = 0; i < pairs; ++i) {
            float t = .16f + .84f * (i + .7f) / pairs;
            Vec3 node = lerp(a, b, t) + sag * (4 * t * (1 - t) * .5f);
            for (int s = 0; s < 2; ++s) {
                Rng r(key.child("leaf", i * 2 + s));
                float turn = (i % 2) * kHalfPi + s * kPi + r.range(-.3f, .3f);
                Vec3 out_dir = f.to_world(radial(turn));
                float lift = .35f + .75f * t + r.range(-.25f, .35f);
                Vec3 dir = normalize(out_dir + axis * lift);
                Vec3 face = normalize(axis - out_dir * .45f + r.unit_sphere() * .32f);
                Vec3 side = normalize(cross(face, dir));
                float len = size * (.72f + .4f * std::sin(kPi * std::min(1.f, .18f + .75f * t))) * r.range(.84f, 1.14f);
                int tone = std::clamp(int(1.1f + 2.2f * t + r.range(-1.1f, 1.3f)), 0, int(greens.size()) - 1);
                blade(m, key.child("blade", i * 2 + s), node + dir * .0014f, dir, side, len, fixed ? fixed : greens[tone]);
            }
        }
    }

    // A clipped spray forks repeatedly just below the shear line. Its tip is
    // at z = 1 decimetre so placement can put it exactly on the cut face.
    void sprig(int variant) {
        Prototype p;
        p.name = "Clipped boxwood spray " + std::to_string(variant);
        auto wood = strands("Spray twigs", twig, twigs, false);
        Mesh m;
        m.name = "Boxwood blades";
        m.default_part = leaves;
        m.double_sided = true;
        Seed key = seed.child("sprig", variant);
        Rng r(key);
        leafy(m, wood, key.child("main"), {}, up * .096f, 5, .0225f, 0);
        int forks = 5 + variant % 3;
        float phase = r.uniform() * kTwoPi;
        for (int i = 0; i < forks; ++i) {
            Rng q(key.child("fork", i));
            float t = .12f + .56f * i / forks;
            float spread = q.range(.45f, 1.0f);
            float reach = (.103f - t * .096f) * q.range(.84f, 1.02f);
            Vec3 a = up * (t * .096f);
            Vec3 b = a + (up + radial(phase + i * divergence) * spread) * reach;
            leafy(m, wood, key.child("side", i), a, b, q.range_int(4, 5), .0215f, 0);
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(wood));
        prototype(std::move(p));
    }

    void new_shoot(int variant) {
        Prototype p;
        p.name = "Extension growth " + std::to_string(variant);
        auto wood = strands("Green shoots", young, twigs, false);
        Mesh m;
        m.name = "Soft new blades";
        m.default_part = flush;
        m.double_sided = true;
        Seed key = seed.child("flush", variant);
        Rng r(key);
        for (int i = 0; i < 2; ++i) {
            float reach = r.range(.055f, .1f);
            Vec3 b = up * reach + r.unit_sphere() * .016f;
            leafy(m, wood, key.child("shoot", i), {}, b, 5, .017f, young);
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(wood));
        prototype(std::move(p));
    }

    struct Skin { Vec3 p, n; };

    // The shears follow a string line, so error is long-wave and slight. The
    // faces lean in toward the top to keep light on the lower foliage.
    Skin skin(Vec3 on_box) const {
        constexpr float round = .085f;
        Vec3 core = half - Vec3(round);
        Vec3 q{clampf(on_box.x, -core.x, core.x), clampf(on_box.y, -core.y, core.y), clampf(on_box.z, -core.z, core.z)};
        Vec3 n = normalize(on_box - q);
        Vec3 p = q + n * round;
        float batter = 1 - .035f * (p.z + half.z) / height;
        p.y *= batter;
        Vec3 w = p + Vec3{3.1f, 7.7f, 1.3f} * (1 + float(seed.value % 97));
        float plants = .011f * std::cos(p.x * kTwoPi / .46f);
        p += n * (.034f * gradient_noise(w * 1.25f) + .015f * gradient_noise(w * 4.3f) + plants * (1 - std::abs(n.z)));
        p.z += half.z + .045f;
        return {p, n};
    }

    Vec3 box_point(Rng& r) const {
        float top = 4 * half.x * half.y, front = 4 * half.x * half.z, end = 4 * half.y * half.z;
        float pick = r.uniform() * (top + 2 * front + 2 * end);
        float u = r.range(-1, 1), v = r.range(-1, 1);
        if ((pick -= top) < 0) return {u * half.x, v * half.y, half.z};
        if ((pick -= 2 * front) < 0) return {u * half.x, pick < -front ? half.y : -half.y, v * half.z};
        return {pick < end ? half.x : -half.x, u * half.y, v * half.z};
    }

    // Thinning follows real causes: shaded skirts near the soil, dieback in
    // one or two plants, and wind or fire damage.
    float cover(Vec3 p) const {
        float skirt = smoothstep(.02f, .24f, p.z + .06f * gradient_noise(p * 3.1f));
        float dieback = smoothstep(.40f, .62f, gradient_noise(p * 1.55f + Vec3{11.3f, 2.1f, 5.9f}) + .1f * env.weathering);
        float hurt = env.wind_damage * smoothstep(.0f, .5f, gradient_noise(p * 2.3f)) + env.burn_severity * .82f;
        float youth = (1 - env.age) * .16f;
        return saturate((.3f + .7f * skirt) * (1 - .62f * dieback) * (1 - hurt) - youth);
    }

    void framework() {
        frame.name = "Buxus sempervirens";
        int plants = std::max(2, int(std::round(2 * half.x / .46f)));
        for (int i = 0; i < plants; ++i) {
            Seed plant = seed.child("plant", i);
            Rng r(plant);
            float slot = 2 * half.x / plants;
            float dx = r.range(-.04f, .04f), dy = r.range(-.05f, .05f);
            Vec3 foot{-half.x + slot * (i + .5f) + dx, dy, 0};
            int count = 5 + r.range_int(0, 3);
            float phase = r.uniform() * kTwoPi;
            for (int j = 0; j < count; ++j) {
                Seed key = plant.child("stem", j);
                Rng q(key);
                float angle = phase + j * divergence;
                Vec3 dir = radial(angle);
                float thick = q.range(.0085f, .0165f) * (.7f + .5f * env.age);
                int node = frame.add_node({foot + dir * .025f - up * .16f, thick * 1.35f, -1, bark, stems, 0});
                node = frame.add_node({foot + dir * .04f + up * .02f, thick * 1.12f, node, bark, stems, 0});
                float lean = q.range(.10f, .34f);
                climb(key, node, normalize(up + dir * lean), height * q.range(.74f, .9f), thick, 0, slot);
            }
        }
        TubeMeshOptions opts;
        opts.radial_segments_base = 10;
        opts.radial_segments_min = 4;
        opts.subdivisions_per_segment = 1;
        opts.bark_ridge_depth = .06f;
        Mesh m = geom_ops::mesh_tube_graph(frame, opts, seed.child("frame"));
        m.name = "Boxwood stems";
        m.uvs = {};
        m.tangents = {};
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            auto& a = m.attrs[i];
            a.height_above_ground = p.z;
            a.sky_exposure = .15f;
            a.ao = .55f;
            a.color_jitter = clampf(1.4f * gradient_noise(p * 14), -1, 1);
        }
        out.meshes.push_back(std::move(m));
    }

    bool interior(Vec3 p, float margin) const {
        return std::abs(p.x) < half.x - margin && std::abs(p.y) < half.y - margin && p.z < height - margin;
    }

    void climb(Seed key, int node, Vec3 dir, float reach, float thick, int order, float slot) {
        Rng r(key);
        int steps = std::max(3, int(reach / .085f));
        Vec3 pos = frame.nodes[node].pos;
        for (int i = 1; i <= steps; ++i) {
            float t = float(i) / steps;
            dir = normalize(dir + r.unit_sphere() * .24f + up * .05f);
            Vec3 next = pos + dir * (reach / steps);
            if (!interior(next, .085f)) return;
            pos = next;
            node = frame.add_node({pos, std::max(.0016f, thick * (1 - .74f * t)), node, order < 2 ? bark : twig, stems,
                                   uint8_t(order), 1 - t});
            if (order >= 2 || t < .2f) continue;
            int forks = order == 0 ? 2 : 1;
            for (int j = 0; j < forks; ++j) {
                Rng q(key.child("fork", i * 4 + j));
                float a = q.uniform() * kTwoPi, rise = q.range(.15f, .9f);
                Vec3 side = normalize(radial(a) + up * rise);
                float len = (order == 0 ? .42f : .19f) * q.range(.6f, 1.15f);
                climb(key.child("branch", i * 4 + j), node, side, len, thick * (order ? .46f : .5f), order + 1, slot);
            }
        }
    }

    void foliage() {
        // Hash woody nodes into cells for the nearest connection of each spray.
        auto nearest = [&](Vec3 p) {
            int best = 0;
            float d = 1e9f;
            for (int i = 0; i < int(frame.nodes.size()); ++i) {
                if (std::abs(frame.nodes[i].pos.x - p.x) > .3f) continue;
                float e = length_sq(frame.nodes[i].pos - p);
                if (e < d) { d = e; best = i; }
            }
            return best;
        };
        auto inner = strands("Interior twigs", twig, twigs, false);
        float area = 4 * (half.x * half.y + 2 * half.x * half.z + 2 * half.y * half.z);
        int count = int(area * 690 * density);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("spray", i));
            auto [p, n] = skin(box_point(r));
            if (p.z < .055f || !r.chance(cover(p))) continue;
            bool under = r.chance(.3f);
            float depth = under ? r.range(.035f, .085f) : std::abs(r.normal(0, .0085f));
            float light = n.z > .5f ? .25f : .62f;
            Vec3 axis = normalize(n + up * light + r.unit_sphere() * .42f);
            float scale = r.range(.82f, 1.22f);
            Vec3 tip = p - n * depth;
            Vec3 base = tip - axis * (.1f * scale);
            InstanceState s;
            s.instance_id = uint32_t(i + 1);
            float patch = gradient_noise(p * 2.7f);
            float bright = clampf(1 + .2f * patch + r.range(-.13f, .13f), .6f, 1.4f) * (under ? .86f : 1);
            float yellow = r.chance(.035f) ? 1.5f : 1 + .16f * patch;
            s.tint_scale = Vec3{bright * yellow, bright, bright * .92f};
            // Snow lodges on the flat top but slides off the clipped sides.
            s.snow = .6f * env.snow_load * std::max(0.f, n.z);
            float roll = r.uniform() * kTwoPi;
            out.instances[sprigs + r.range_int(0, sprig_variants - 1)].add(orient(base, axis, roll, scale), s);
            if (i % 2) continue;
            auto& hub = frame.nodes[nearest(base)];
            float gap = length(hub.pos - base);
            if (gap > .4f) continue;
            Vec3 mid = lerp(hub.pos, base, .55f) + r.unit_sphere() * (.14f * gap) - up * (.05f * gap);
            shoot(inner, hub.pos, mid, base, std::min(hub.radius, .0021f), .0011f, r.range(-.7f, .7f));
        }
        out.curves.push_back(std::move(inner));

        // Growth since the last clipping, strongest on the sunlit top.
        float spring = std::exp(-90 * (env.season - .31f) * (env.season - .31f));
        int escapes = int(area * (9 + 95 * spring + 10 * env.moisture) * density);
        for (int i = 0; i < escapes; ++i) {
            Rng r(seed.child("escape", i));
            auto [p, n] = skin(box_point(r));
            if (p.z < .25f || !r.chance(cover(p) * (n.z > .4f ? 1.f : .5f))) continue;
            Vec3 axis = normalize(n + up * .9f + r.unit_sphere() * .4f);
            InstanceState s;
            s.instance_id = uint32_t(100000 + i);
            s.tint_scale = Vec3(r.range(.72f, 1.12f));
            float roll = r.uniform() * kTwoPi, scale = r.range(.45f, .95f);
            out.instances[shoots + r.range_int(0, flush_variants - 1)].add(orient(p - n * .028f, axis, roll, scale), s);
        }
    }

    Vec2 bed_size() const { return {half.x + .25f, half.y + .23f}; }

    // Signed distance outward from the inner face of the sett edging.
    float edge(Vec3 p) const {
        Vec2 b = bed_size();
        float dx = std::abs(p.x) - b.x, dy = std::abs(p.y) - b.y;
        return length(Vec2{std::max(dx, 0.f), std::max(dy, 0.f)}) + std::min(std::max(dx, dy), 0.f);
    }

    float mound(Vec3 p) const {
        float d = edge(p);
        float crown = .052f * smoothstep(0, -.2f, d);
        float lumps = .013f * gradient_noise(p * 7) + .006f * gradient_noise(p * 21);
        return d > .03f ? -.1f : crown + lumps + .004f;
    }

    void mulch_bed() {
        for (int i = 0; i < chip_variants; ++i) {
            Seed key = seed.child("chip", i);
            Rng r(key);
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_planes = 7;
            o.fracture_strength = .45f;
            o.flatten_bottom = 0;
            o.material = mulch;
            o.part = bed;
            float w = r.range(.0055f, .012f), h = r.range(.0022f, .0045f);
            Mesh m = geom_ops::make_displaced_rock(key, {.026f, w, h}, o);
            float bend = r.range(-7, 7);
            for (size_t k = 0; k < m.positions.size(); ++k) {
                Vec3& p = m.positions[k];
                p.y += bend * p.x * p.x;
                p.z += .6f * bend * p.x * p.x;
                m.attrs[k].height_above_ground = .3f;
                m.attrs[k].ao = .9f;
            }
            geom_ops::compute_normals(m);
            m.uvs = {};
            m.tangents = {};
            Prototype p;
            p.name = "Bark chip " + std::to_string(i);
            p.meshes.push_back(std::move(m));
            int id = prototype(std::move(p));
            if (!i) chips = id;
        }
        for (int i = 0; i < shed_variants; ++i) {
            Mesh m;
            m.name = "Shed blade";
            m.default_part = litter;
            m.double_sided = true;
            blade(m, seed.child("shed", i), {-.011f, 0, .001f}, {1, 0, 0}, {0, 1, 0}, .022f, i % 2 ? greens[1] : tan_leaf, true);
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = "Shed boxwood leaf " + std::to_string(i);
            p.meshes.push_back(std::move(m));
            int id = prototype(std::move(p));
            if (!i) sheds = id;
        }
        Mesh m;
        m.name = "Mulch bed";
        m.default_part = bed;
        m.default_material = compost;
        Vec2 size = bed_size() + Vec2{.05f, .05f};
        int nx = int(size.x / .022f), ny = int(size.y / .022f);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{size.x * (2.f * i / nx - 1), size.y * (2.f * j / ny - 1), 0};
                p.z = std::max(-.12f, mound(p));
                m.positions.push_back(p);
                SurfaceAttrs a;
                a.height_above_ground = std::max(0.f, p.z);
                a.color_jitter = clampf(1.7f * gradient_noise(p * 11), -1, 1);
                a.sky_exposure = .6f;
                m.attrs.push_back(a);
                if (i && j) {
                    uint32_t k = uint32_t(m.positions.size()) - 1, w = uint32_t(nx) + 1;
                    m.indices.insert(m.indices.end(), {k - w - 1, k - w, k, k - w - 1, k, k - 1});
                }
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        auto place = [&](Rng& r) {
            float u = r.range(-1, 1), v = r.range(-1, 1);
            Vec3 p{size.x * u, size.y * v, 0};
            p.z = mound(p);
            return p;
        };
        int count = int(size.x * size.y * 4 * 2000);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("mulch", i));
            Vec3 p = place(r);
            float d = edge(p);
            if (d > .02f) continue;
            // Leave the deep shade under the hedge coarser and sparser.
            if (d < -.55f && r.chance(.5f)) continue;
            float yaw = r.uniform() * kTwoPi;
            Vec3 lay = normalize(up + r.unit_sphere() * .38f);
            float scale = .5f + 1.15f * std::pow(r.uniform(), 2.f);
            InstanceState s;
            float fresh = r.uniform();
            float tone = r.range(.5f, 1.35f);
            s.tint_scale = Vec3{tone * (1 + .5f * fresh * fresh), tone * (1 + .22f * fresh * fresh), tone};
            p.z = std::max(p.z, 0.f) + .003f + .004f * r.uniform();
            out.instances[chips + r.range_int(0, chip_variants - 1)].add(orient(p, lay, yaw, scale), s);
        }
        int fallen = int(half.x * half.y * 4 * 150);
        for (int i = 0; i < fallen; ++i) {
            Rng r(seed.child("fallen", i));
            Vec3 p = place(r);
            float d = edge(p);
            if (d > .02f) continue;
            Vec3 lay = normalize(up + r.unit_sphere() * .4f);
            float yaw = r.uniform() * kTwoPi, scale = r.range(.75f, 1.1f);
            InstanceState s;
            s.tint_scale = Vec3(r.range(.45f, 1.1f));
            p.z = std::max(p.z, 0.f) + .007f;
            out.instances[sheds + r.range_int(0, shed_variants - 1)].add(orient(p, lay, yaw, scale), s);
        }
    }

    // Reused granite setts are laid end to end on a haunch, so every one sits
    // at its own height and angle with a dark soil joint between neighbours.
    void edging() {
        for (int i = 0; i < sett_variants; ++i) {
            Seed key = seed.child("sett", i);
            Rng r(key);
            float w = r.range(.044f, .05f);
            Mesh m = geom_ops::make_box({.0895f, w, .075f}, granite, kerb, 7);
            for (size_t k = 0; k < m.positions.size(); ++k) {
                Vec3& p = m.positions[k];
                // Pull the arrises in to worn, uneven radii.
                Vec3 h{.0895f, w, .075f}, core = h - Vec3(.013f);
                Vec3 q{clampf(p.x, -core.x, core.x), clampf(p.y, -core.y, core.y), clampf(p.z, -core.z, core.z)};
                Vec3 d = p - q;
                if (length_sq(d) > 1e-10f) p = q + normalize(d) * .013f;
                Vec3 g = p * 26 + Vec3(7.f * i);
                p += normalize(p) * (.0042f * gradient_noise(g) + .0022f * gradient_noise(g * 2.7f));
                auto& a = m.attrs[k];
                a.color_jitter = clampf(1.2f * gradient_noise(g * .8f), -1, 1);
                a.height_above_ground = .2f;
                a.ao = p.z < -.02f ? .5f : 1;
            }
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = "Granite sett " + std::to_string(i);
            p.meshes.push_back(std::move(m));
            int id = prototype(std::move(p));
            if (!i) setts = id;
        }
        auto joints = strands("Joint grass", mat_id(B::LiveGrass), weeds, true);
        Vec2 b = bed_size() + Vec2{.05f, .05f};
        for (int side = 0; side < 4; ++side) {
            bool lengthwise = side % 2 == 0;
            float run = lengthwise ? b.x + .05f : b.y - .05f;
            float off = (side < 2 ? 1.f : -1.f) * (lengthwise ? b.y : b.x);
            int count = std::max(1, int(std::round(2 * run / .19f)));
            for (int i = 0; i < count; ++i) {
                Rng r(seed.child("kerb", side * 1000 + i));
                float along = run * (2 * (i + .5f) / count - 1), out_by = off + r.range(-.004f, .004f);
                float z = -.032f + r.range(-.006f, .006f), yaw = r.range(-.022f, .022f) + (lengthwise ? 0 : kHalfPi);
                float pitch = r.range(-.02f, .02f), tone = r.range(.68f, 1.25f), warm = r.range(-.06f, .08f);
                Vec3 p{lengthwise ? along : out_by, lengthwise ? out_by : along, z};
                InstanceState s;
                s.tint_scale = Vec3{tone * (1 + warm), tone, tone * (1 - warm)};
                Mat4 xf = Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(pitch) * Mat4::scale({run / (count * .095f), 1, 1});
                out.instances[setts + r.range_int(0, sett_variants - 1)].add(xf, s);
                if (!r.chance(.13f + .2f * env.weathering * env.moisture)) continue;
                Vec3 joint = p + (lengthwise ? Vec3{run / count, 0, 0} : Vec3{0, run / count, 0});
                joint.z = -.005f;
                for (int k = 0; k < 16; ++k) {
                    Vec2 d = r.disk();
                    Vec3 foot = joint + Vec3{d.x * .02f, d.y * .035f, 0};
                    float h = r.range(.035f, .1f), w = r.range(.0007f, .0014f);
                    Vec3 lean = Vec3{d.x, d.y, 0} * (h * .7f);
                    joints.add_strand({foot, foot + up * (h * .6f) + lean * .3f, foot + up * h + lean}, {w, w * .8f, w * .1f}, d.x);
                }
            }
        }
        out.curves.push_back(std::move(joints));
    }

    void gravel() {
        for (int i = 0; i < grit_variants; ++i) {
            Seed key = seed.child("grit", i);
            Rng r(key);
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_strength = .3f;
            o.flatten_bottom = 0;
            o.material = grit;
            o.part = path;
            float w = r.range(.0052f, .0072f), h = r.range(.0036f, .0055f);
            Mesh m = geom_ops::make_displaced_rock(key, {.0075f, w, h}, o);
            for (auto& a : m.attrs) a.height_above_ground = .3f;
            m.uvs = {};
            m.tangents = {};
            Prototype p;
            p.name = "Path gravel " + std::to_string(i);
            p.meshes.push_back(std::move(m));
            int id = prototype(std::move(p));
            if (!i) stones = id;
        }
        Vec2 size = bed_size() + Vec2{.62f, .62f};
        int count = int(4 * size.x * size.y * 3400);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("stone", i));
            float u = r.range(-1, 1), v = r.range(-1, 1);
            Vec3 p{size.x * u, size.y * v, .001f};
            float d = edge(p) - .1f;
            // Feet and rain sort loose stone against the edging.
            float loose = std::exp(-6.5f * std::max(d, 0.f)) * (.7f + .7f * gradient_noise(p * 3.1f));
            if (d < 0 ? !r.chance(d < -.1f && d > -.3f ? .0015f : 0) : !r.chance(loose * (1 - smoothstep(.36f, .5f, d)))) continue;
            if (d < 0) p.z = mound(p) + .006f;
            InstanceState s;
            float tone = r.range(.55f, 1.5f), warm = r.range(-.12f, .12f);
            s.tint_scale = Vec3{tone * (1 + warm), tone, tone * (1 - warm)};
            float yaw = r.uniform() * kTwoPi, scale = r.range(.55f, 1.45f);
            Vec3 lay = normalize(up + r.unit_sphere() * .3f);
            out.instances[stones + r.range_int(0, grit_variants - 1)].add(orient(p, lay, yaw, scale), s);
        }
    }

    void grow() {
        auto& h = out.terrain_hint;
        h.preferred_target_z = height * .47f;
        h.preferred_camera_dist = 5.5f;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_radius = 0;
        h.scatter_grass = false;
        CutoutVolume pad;
        pad.half_extents = {half.x + .7f, half.y + .7f, 1};
        pad.blend_width = 1.2f;
        pad.surface_material = mat_id(B::GravelRoad);
        out.cutouts.push_back(pad);

        for (int i = 0; i < sprig_variants; ++i) sprig(i);
        shoots = int(out.prototypes.size());
        for (int i = 0; i < flush_variants; ++i) new_shoot(i);
        framework();
        foliage();
        mulch_bed();
        edging();
        gravel();
        out.skeletons.push_back(std::move(frame));
        out.estimated_mass_kg = 58.0 * (8.0 * half.x * half.y * half.z);
        for (auto& c : out.curves) {
            c.vertices.shrink_to_fit();
            c.indices.shrink_to_fit();
            c.vertex_tints.shrink_to_fit();
            c.vertex_v.shrink_to_fit();
        }
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "boxwood_hedge_section";
    out.category = "vegetation.shrub";
    Hedge(out, env, seed, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("boxwood_hedge_section", "vegetation.shrub", "Clipped formal boxwood hedge (Buxus sempervirens)", generate)
