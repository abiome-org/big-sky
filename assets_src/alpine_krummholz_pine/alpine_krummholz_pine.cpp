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
constexpr int tuft_variants = 9;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

Mat4 orient(Vec3 p, Vec3 axis, float roll, float scale) {
    Basis b = Basis::from_normal(axis);
    Vec3 x = b.to_world(radial(roll)) * scale;
    return Mat4::from_basis(x, cross(b.normal, x), b.normal * scale, p);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

// The plant is laid out in a wind frame: s runs leeward from the shelter
// boulders, n runs across the wind and z is up. All lengths are in metres.
struct Krummholz {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph frame;
    PartId stem = out.register_part("Prostrate limbs", "tree.trunk");
    PartId branch = out.register_part("Mat branches", "tree.branch");
    PartId snag = out.register_part("Bleached leaders", "tree.deadwood");
    PartId twig = out.register_part("Branchlets", "tree.twig");
    PartId foliage = out.register_part("Five-needle fascicles", "tree.foliage");
    PartId rock_part = out.register_part("Granite slabs", "ground.rock");
    PartId soil_part = out.register_part("Alpine grus", "ground.soil");
    PartId litter = out.register_part("Needle duff", "ground.litter");
    PartId sedge_part = out.register_part("Alpine sedge", "ground.grass");
    MaterialId bark, silver, twig_bark, check, needle, new_needle, dead_needle, granite, grus;
    float height, reach, width, slope, wind;
    Vec3 lee, across;
    std::array<uint32_t, tuft_variants> tufts{};
    CurveSet twigs, dead_twigs, checks;

    struct Slab {
        Vec3 center, radii;
    };
    std::vector<Slab> slabs;

    Krummholz(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(2.55f, 3.05f) * (.8f + .3f * env.age)), 1, 5);
        reach = clampf(params.get_float("length", height * r.range(1.6f, 1.76f)), 1.5f, 9);
        width = clampf(params.get_float("width", height * r.range(1.14f, 1.28f)), 1, 7);
        wind = r.range(-.3f, .18f);
        lee = radial(wind);
        across = cross(up, lee);
        slope = 5;
        materials();
        frame.name = "Pinus albicaulis";
        twigs = strands("Live branchlets", twig_bark, twig, Type::RoundBSpline);
        dead_twigs = strands("Bleached twigs", silver, snag, Type::RoundBSpline);
        checks = strands("Drying checks", check, snag, Type::FlatLinear);
        auto& h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 3;
        h.slope_deg = slope;
        h.relief_amplitude = 0;
        h.scatter_grass = false;
        h.preferred_target_z = .4f * height;
        h.preferred_camera_dist = 1.5f * height;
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
            m.weathering_tint = color * .6f;
            return m;
        };
        auto wood = opaque(B::PonderosaBarkOuter, "Whitebark pine bark", {.172f, .147f, .124f}, .27f, .88f, .42f, 44);
        wood.density_kg_m3 = 420;
        bark = lib.register_material(wood);
        // Ice abrasion strips the bark and polishes the exposed grain.
        silver = lib.register_material(
            opaque(B::WeatheredTimber, "Ice-blasted heartwood", {.335f, .296f, .25f}, .42f, .78f, .34f, 74));
        twig_bark = lib.register_material(
            opaque(B::PonderosaBarkOuter, "Whitebark branchlet", {.148f, .104f, .068f}, .28f, .82f, .2f, 120));
        check = lib.register_material(
            opaque(B::PonderosaBarkFissure, "Heartwood check", {.062f, .05f, .041f}, .1f, .96f, .1f, 90));

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.name = "Whitebark needle";
        leaf.reflectance = {{.024f, .026f, .029f, .054f, .0745f, .045f, .0315f, .025f, .198f, .388f, .427f, .386f}};
        leaf.transmittance = {{.004f, .005f, .007f, .022f, .038f, .018f, .01f, .006f, .085f, .19f, .214f, .182f}};
        leaf.coat_weight = .24f;
        leaf.coat_roughness = .3f;
        leaf.weathering_tint = {.04f, .044f, .022f};
        needle = lib.register_material(leaf);
        leaf.name = "Whitebark new needle";
        leaf.reflectance = {{.033f, .036f, .041f, .084f, .114f, .071f, .049f, .034f, .24f, .44f, .475f, .43f}};
        new_needle = lib.register_material(leaf);
        auto burnt = lib.get(mat_id(B::PonderosaNeedleDry));
        burnt.name = "Wind-burned needle";
        burnt.reflectance = Spectrum12::from_rgb_and_nir({.215f, .098f, .037f}, .36f);
        burnt.transmittance = Spectrum12::from_rgb_and_nir({.07f, .028f, .009f}, .17f);
        burnt.weathering_tint = {.15f, .085f, .045f};
        dead_needle = lib.register_material(burnt);

        auto stone = opaque(B::SierraGranite, "Frost-riven granite", {.23f, .212f, .19f}, .26f, .84f, .3f, 85);
        granite = lib.register_material(stone);
        grus = lib.register_material(
            opaque(B::GravelRoad, "Alpine grus", {.186f, .158f, .126f}, .23f, .92f, .46f, 58));
    }

    Vec3 world(float s, float n, float z = 0) const { return lee * s + across * n + up * z; }

    // -- Ground ---------------------------------------------------------

    float plane(float x, float y) const { return std::tan(deg_to_rad(slope)) * (.8f * x + .6f * y); }

    // Elliptical distance in the wind frame, centred on the whole patch.
    float edge(Vec3 p) const {
        float s = (dot(p, lee) - .42f * reach) / (.5f * reach + 1.05f);
        float n = dot(p, across) / (.5f * width + .95f);
        return length(Vec2{s, n}) + .26f * fbm(p * 1.05f + Vec3(6), 4);
    }

    float grus_height(float x, float y) const {
        Vec3 p{x, y, 0};
        float inside = 1 - smoothstep(.62f, .99f, edge(p));
        float s = dot(p, lee), n = dot(p, across);
        // Fines and duff collect in the wind shadow beneath the mat.
        float drift = .13f * smoothstep(-.1f, .7f, s) * (1 - smoothstep(.62f * reach, reach, s)) *
                      std::exp(-n * n / (.12f * width * width));
        float lumps = .05f * fbm(p * 1.6f, 5) + .009f * gradient_noise(p * 10);
        return plane(x, y) + inside * (.03f + drift + lumps) - .028f * (1 - inside);
    }

    Vec3 on_ground(Vec3 p) const { return {p.x, p.y, std::max(plane(p.x, p.y), grus_height(p.x, p.y))}; }

    void grus_sheet() {
        Mesh m;
        m.name = "Fellfield grus";
        m.default_material = grus;
        m.default_part = soil_part;
        Vec3 c = lee * (.42f * reach);
        float e = .5f * std::max(reach, width) + 1.35f;
        int n = std::min(270, int(2 * e / .026f));
        std::vector<int> ids(size_t(n + 1) * (n + 1), -1);
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p{c.x - e + 2 * e * i / n, c.y - e + 2 * e * j / n, 0};
                float d = edge(p);
                p.z = grus_height(p.x, p.y);
                if (p.z < plane(p.x, p.y) - .024f)
                    continue;
                ids[size_t(j) * (n + 1) + i] = int(m.positions.size());
                float s = dot(p, lee) / reach, across_mat = dot(p, across) / (.5f * width);
                float shade = std::max(std::abs(s - .52f) / .5f, std::abs(across_mat));
                float duff = 1 - smoothstep(.62f, 1.06f, shade + .5f * fbm(p * 1.7f, 4));
                float grit = smoothstep(-.12f, .38f, fbm(p * 3.4f + Vec3(4), 4));
                Vec3 col = lerp({.137f, .108f, .08f}, {.222f, .197f, .166f}, grit);
                col = lerp(col, {.092f, .058f, .035f}, .84f * duff);
                col = lerp(col, {.182f, .159f, .131f}, smoothstep(.66f, .96f, d));
                m.vertex_albedo.emplace_back(col, col.x * 1.27f);
                SurfaceAttrs a;
                a.color_jitter = clampf(.9f * gradient_noise(p * 8), -1, 1);
                a.moisture = .3f * env.moisture;
                m.attrs.push_back(a);
                m.positions.push_back(p);
            }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                size_t k = size_t(j) * (n + 1) + i;
                int a = ids[k], b = ids[k + 1], d = ids[k + n + 1], q = ids[k + n + 2];
                if (a < 0 || b < 0 || q < 0 || d < 0)
                    continue;
                for (int v : {a, b, q, a, q, d})
                    m.indices.push_back(uint32_t(v));
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    // Convex joint block: sheeting planes above and below, two near-vertical
    // joint sets, and corners knocked off by frost.
    Mesh joint_block(Seed key, Vec3 radii, int level) const {
        RockOptions o;
        o.subdivisions = level;
        o.fracture_planes = 0;
        o.ridge_strength = 0;
        o.micro_roughness = 0;
        o.flatten_bottom = 0;
        o.material = granite;
        o.part = rock_part;
        Mesh m = geom_ops::make_displaced_rock(key, {1, 1, 1}, o);
        Rng r(key.child("joints"));
        std::vector<Vec4> planes;
        auto cut = [&](Vec3 n, float d) { planes.emplace_back(normalize(n), d); };
        for (float side : {-1.f, 1.f}) {
            for (int axis = 0; axis < 3; ++axis) {
                Vec3 n = axis == 0 ? Vec3{side, 0, 0} : axis == 1 ? Vec3{0, side, 0} : Vec3{0, 0, side};
                Vec3 skew = r.unit_sphere() * .24f;
                float d = r.range(.54f, .66f);
                cut(n + skew, d);
            }
        }
        for (int i = 0; i < 16; ++i) {
            Vec3 n = r.unit_sphere();
            float d = r.range(.66f, .88f);
            cut(n, d);
        }
        Vec3 offset = r.unit_sphere() * 13;
        float size = max_component(radii);
        for (auto& p : m.positions) {
            Vec3 dir = normalize(p);
            float limit = 10;
            for (const auto& c : planes) {
                float cosine = dot(c.xyz(), dir);
                if (cosine > .02f)
                    limit = std::min(limit, c.w / cosine);
            }
            Vec3 q = dir * limit * radii;
            // Spalled steps on the faces and a worn arris between them.
            float spall = fbm(q / size * 4.1f + offset, 4);
            float step = .018f * smoothstep(.05f, .08f, spall) + .013f * smoothstep(-.2f, -.17f, spall);
            step += .013f * fbm(q / size * 11 + offset, 5);
            p = q - dir * (size * step);
        }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        m.vertex_albedo.clear();
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], q = p / size + offset;
            Vec3 c = Vec3{.218f, .2f, .178f} * (.9f + .8f * fbm(q * 3, 5) + .5f * fbm(q * 21, 3));
            float iron = smoothstep(.02f, .27f, fbm(q * 2.2f + Vec3(5), 4));
            c = lerp(c, {.236f, .172f, .117f}, .5f * iron);
            // Map lichen and black rock tripe prefer the weathered tops.
            float open = .3f * m.normals[i].z;
            float black = smoothstep(.19f, .27f, fbm(q * 9 + Vec3(9), 5) + open * .4f);
            float map = smoothstep(.33f, .39f, fbm(q * 11 + Vec3(17), 3) + open * .6f);
            c = lerp(c, {.064f, .062f, .056f}, .8f * black);
            c = lerp(c, {.19f, .196f, .092f}, .55f * map);
            m.vertex_albedo.emplace_back(c, luminance(c) * 1.12f + .09f * map);
            auto& a = m.attrs[i];
            a.height_above_ground = 1.5f;
            a.sky_exposure = saturate(.5f + .5f * m.normals[i].z);
            a.ao = 1;
        }
        m.uvs.clear();
        m.tangents.clear();
        return m;
    }

    void granite_slabs() {
        // Windward shelter stones first, then slabs along both flanks.
        struct Site {
            float s, n, size, yaw, tilt;
        };
        constexpr Site sites[] = {{-.42f, .34f, 1.3f, .5f, .34f},   {-.16f, -.92f, 1.02f, -.45f, .42f},
                                  {.62f, 1.5f, .9f, .25f, .1f},     {-1.0f, -.42f, .66f, 1.9f, .1f},
                                  {-.62f, 1.3f, .47f, 1.2f, .5f},   {1.62f, -1.7f, .56f, -.2f, .25f},
                                  {-1.25f, .62f, .3f, .9f, .16f},   {3.5f, -1.12f, .33f, 1.6f, .2f},
                                  {-.72f, -1.5f, .34f, .7f, .3f},   {-1.5f, -.95f, .22f, .1f, .2f},
                                  {1.5f, 2.05f, .2f, 2.2f, .2f},    {.95f, 2.0f, .27f, .4f, .4f}};
        float k = height / 2.8f;
        int id = 0;
        for (const auto& site : sites) {
            Seed key = seed.child("slab", id);
            Rng r(key);
            float size = site.size * k * r.range(.9f, 1.1f);
            float broad = r.range(.62f, .84f);
            float thick = r.range(.38f, .56f);
            Vec3 radii = Vec3{1, broad, thick} * size;
            Mesh m = joint_block(key, radii, id < 6 ? 5 : 4);
            float ds = r.range(-.12f, .12f);
            float dn = r.range(-.12f, .12f);
            Vec3 base = on_ground(world((site.s + ds) * k, (site.n + dn) * k));
            // Slabs lean into the wind like shingles.
            Vec3 tilt = normalize(up - lee * site.tilt + across * r.range(-.16f, .16f));
            float yaw = wind + site.yaw + r.range(-.3f, .3f);
            Vec3 center = base + up * (radii.z * .3f);
            Mat4 xf = orient(center, tilt, yaw, 1);
            for (auto& p : m.positions)
                p = xf.transform_point(p);
            for (auto& n : m.normals)
                n = xf.transform_vector(n);
            slabs.push_back({center, radii});
            out.meshes.push_back(std::move(m));
            ++id;
        }
        constexpr int kinds = 8;
        std::array<InstanceGroup, kinds> groups;
        for (int i = 0; i < kinds; ++i) {
            Seed key = seed.child("clast", i);
            Rng r(key);
            float broad = r.range(.55f, .92f);
            float thick = r.range(.34f, .7f);
            Prototype p;
            p.name = "Frost-riven clast " + std::to_string(i);
            p.meshes.push_back(joint_block(key, {1, broad, thick}, i < 4 ? 3 : 2));
            groups[i].prototype_index = out.add_prototype(std::move(p));
        }
        struct Class {
            const char* tag;
            int count, first, last;
            float small, large, bias;
        };
        constexpr Class classes[] = {{"block", 230, 0, 3, .04f, .16f, 2.6f}, {"gravel", 6800, 4, 7, .006f, .045f, 3.4f}};
        for (const auto& grade : classes)
            for (int i = 0; i < grade.count; ++i) {
                Rng r(seed.child(grade.tag, i));
                Vec2 d = r.disk();
                Vec3 p = world(.42f * reach + d.x * (.5f * reach + 1.1f), d.y * (.5f * width + 1));
                float e = edge(p);
                float keep = (.42f + 1.25f * fbm(p * 1.2f + Vec3(9), 3)) * (1 - smoothstep(.72f, 1.12f, e));
                bool kept = r.chance(keep);
                float size = lerpf(grade.small, grade.large, std::pow(r.uniform(), grade.bias));
                Vec3 tilt = up + r.unit_sphere() * .55f;
                float yaw = r.uniform() * kTwoPi;
                float shade = r.range(.58f, 1.06f);
                float bury = r.range(-.08f, .28f);
                int kind = r.range_int(grade.first, grade.last);
                if (!kept)
                    continue;
                InstanceState st;
                st.tint_scale = Vec3{shade, shade * .97f, shade * .93f};
                groups[size_t(kind)].add(orient(on_ground(p) + up * (size * bury), tilt, yaw, size), st);
            }
        for (auto& g : groups)
            out.instances.push_back(std::move(g));
    }

    // -- Needles --------------------------------------------------------

    // Fascicles of five stiff, slightly incurved needles crowd the last few
    // years of growth. Older wood behind them carries only scale scars.
    void fascicles(Rng& r, const std::vector<Vec3>& stem, float from, float spacing, CurveSet& old, CurveSet& fresh,
                   CurveSet& dead, float loss) const {
        float total = 0;
        for (size_t i = 1; i < stem.size(); ++i)
            total += length(stem[i] - stem[i - 1]);
        int count = std::max(5, int(total * (1 - from) / spacing));
        float phase = r.uniform() * kTwoPi;
        for (int i = 0; i < count; ++i) {
            float t = from + (1 - from) * (i + .5f) / count;
            float x = t * float(stem.size() - 1);
            size_t k = std::min(size_t(x), stem.size() - 2);
            Vec3 foot = lerp(stem[k], stem[k + 1], x - float(k));
            Vec3 along = normalize(stem[k + 1] - stem[k]);
            Vec3 side = Basis::from_normal(along).to_world(radial(phase + golden * i));
            float open = lerpf(1.02f, .3f, smoothstep(.45f, 1, t)) * r.range(.8f, 1.2f);
            Vec3 axis = normalize(along * std::cos(open) + side * std::sin(open));
            float size = r.range(.034f, .055f) * (1 - .16f * smoothstep(.85f, 1, t));
            bool gone = r.chance(loss * (1.35f - t));
            bool brown = r.chance(.012f + .3f * loss + .07f * (1 - t));
            float tint = r.range(-.7f, .55f);
            auto& set = brown ? dead : t > .8f ? fresh : old;
            Basis frame_of = Basis::from_normal(axis);
            float roll = r.uniform() * kTwoPi;
            for (int j = 0; j < 5; ++j) {
                float len = size * r.range(.88f, 1.1f);
                float splay = r.range(.13f, .34f);
                float width_j = r.range(.00052f, .00072f);
                if (gone)
                    continue;
                Vec3 d = frame_of.to_world(radial(roll + kTwoPi * j / 5));
                Vec3 mid = foot + axis * (.52f * len) + d * (len * splay * .62f);
                Vec3 tip = foot + axis * len + d * (len * splay * .92f) + up * (.06f * len);
                set.add_strand({foot, mid, tip}, {width_j * .8f, width_j, width_j * .22f}, tint);
            }
        }
    }

    void tuft_library() {
        for (int v = 0; v < tuft_variants; ++v) {
            Seed key = seed.child("tuft", v);
            Rng r(key);
            Prototype p;
            p.name = "Whitebark tuft " + std::to_string(v);
            auto wood = strands("Tuft shoots", twig_bark, twig, Type::RoundBSpline);
            auto old = strands("Mature needles", needle, foliage, Type::FlatLinear);
            auto fresh = strands("Current needles", new_needle, foliage, Type::FlatLinear);
            auto dead = strands("Browned needles", dead_needle, foliage, Type::FlatLinear);
            float len = r.range(.12f, .17f);
            float loss = .04f + .93f * env.burn_severity;
            int shoots = 4 + v % 3;
            for (int i = 0; i < shoots; ++i) {
                Rng b(key.child("shoot", i));
                Vec3 side = radial(golden * i + v);
                float size = i ? len * b.range(.5f, .85f) : len;
                Vec3 start = up * (i ? len * b.range(.08f, .42f) : 0);
                Vec3 dir = i ? normalize(side * b.range(.6f, 1.05f) + up * .85f) : up;
                std::vector<Vec3> pts;
                std::vector<float> radii;
                for (int k = 0; k <= 5; ++k) {
                    float t = k / 5.f;
                    pts.push_back(start);
                    radii.push_back(lerpf(i ? .0023f : .003f, .0019f, t));
                    dir = normalize(dir + b.unit_sphere() * .13f + up * .16f);
                    start += dir * (size / 5);
                }
                wood.add_strand(pts, radii);
                fascicles(b, pts, .16f, .0026f, old, fresh, dead, loss);
                // Resinous terminal bud.
                wood.add_strand({pts.back(), pts.back() + dir * .004f, pts.back() + dir * .009f},
                                {.0021f, .0027f, .0006f});
            }
            for (auto* c : {&wood, &old, &fresh, &dead})
                if (!c->empty())
                    p.curves.push_back(std::move(*c));
            tufts[v] = out.add_prototype(std::move(p));
            out.instances.push_back({tufts[v], {}, {}});
        }
    }

    void tuft(Rng& r, Vec3 p, Vec3 axis, float scale, float light) {
        int kind = r.range_int(0, tuft_variants - 1);
        float roll = r.uniform() * kTwoPi;
        float value = light * r.range(.82f, 1.15f);
        float warm = r.range(.93f, 1.13f);
        // Winter desiccation reddens shoots that stood above the snowpack.
        float exposed = saturate(1 - dot(p, lee) / (.55f * reach)) * smoothstep(.3f, .8f, p.z / height);
        float burned = r.chance(.16f * exposed * (.4f + env.weathering)) ? 1.f : 0.f;
        InstanceState st;
        st.instance_id = uint32_t(r.next_u64());
        st.tint_scale = Vec3{value * warm * (1 + .75f * burned), value * (1 - .08f * burned), value * (1.95f - warm)};
        st.nir_scale = 1 - .25f * burned;
        for (auto& g : out.instances)
            if (g.prototype_index == tufts[size_t(kind)])
                g.add(orient(p, axis, roll, scale), st);
    }

    // -- Woody frame ----------------------------------------------------

    // Top of the wind-planed cushion above local ground: it starts level with
    // the shelter stones, ramps up leeward and ends in a steep rounded nose.
    float canopy(float s, float n) const {
        float t = s / reach;
        if (t < -.02f || t > 1.02f)
            return 0;
        float half = .5f * width * (.62f + .42f * smoothstep(0, .4f, t)) * std::sqrt(saturate(1 - std::pow(std::max(0.f, (t - .5f) / .54f), 2.6f)));
        // Snow banks and rime bite irregular bays out of the margin.
        half *= 1 + .62f * fbm({s * .95f, n > 0 ? 3.f : 11.f, 7}, 3);
        float v = std::abs(n + .3f * width * fbm({t * 3, 2, 7}, 2)) / std::max(.05f, half);
        if (v >= 1)
            return 0;
        float ramp = height * (.23f + .31f * smoothstep(0, .78f, t));
        ramp *= std::pow(std::max(0.f, 1 - std::pow(v, 3.2f)), .5f);
        ramp *= std::sqrt(saturate((1.03f - t) / .2f)) * smoothstep(-.03f, .05f, t);
        // Separate pads and gaps between them.
        float lobes = fbm({s * 1.3f, n * 1.7f, 4}, 3);
        float gap = smoothstep(-.4f, -.24f, fbm({s * 1.05f, n * 1.45f, 27}, 3) + .16f * smoothstep(.2f, .6f, t));
        return std::max(0.f, ramp * gap * (.96f + 1.0f * lobes));
    }

    int add(int parent, Vec3 p, float radius, uint8_t order, MaterialId mat, PartId part) {
        TubeGraph::Node n;
        n.pos = p;
        n.radius = radius;
        n.parent = parent;
        n.material = mat;
        n.part = part;
        n.order = order;
        n.age = env.age;
        return frame.add_node(n);
    }

    // Dark radial checks spiral with the grain of barkless wood.
    void checking(Seed key, int first, int last, int lines) {
        int count = last - first;
        for (int k = 0; k < lines; ++k) {
            Rng r(key.child("check", k));
            int from = r.range_int(0, std::max(0, count - 3));
            int span = std::min(count - from, r.range_int(2, 5));
            float angle = r.uniform() * kTwoPi;
            constexpr int fine = 6;
            std::vector<Vec3> pts;
            std::vector<float> widths;
            for (int s = 0; s < span * fine; ++s) {
                int i = first + from + s / fine;
                float t = float(s % fine) / fine;
                const auto &a = frame.nodes[size_t(i)], &b = frame.nodes[size_t(i) + 1];
                Vec3 dir = normalize(b.pos - a.pos);
                Vec3 ref = normalize(lee + up * .3f - dir * dot(dir, lee + up * .3f));
                float phi = angle + .16f * s + .16f * gradient_noise({s * .4f, angle * 7, 1});
                Vec3 d = ref * std::cos(phi) + cross(dir, ref) * std::sin(phi);
                float radius = lerpf(a.radius, b.radius, t);
                pts.push_back(lerp(a.pos, b.pos, .5f * t + .5f * t * t * (3 - 2 * t)) + d * (radius * .99f));
                widths.push_back(std::min(.0032f, radius * .05f) * std::sin(kPi * (s + .5f) / (span * fine)));
            }
            checks.add_strand(pts, widths, r.range(-.6f, .4f));
        }
    }

    void dead_spray(Seed key, Vec3 p, Vec3 dir, float len, float girth, int depth) {
        Rng r(key);
        constexpr int steps = 7;
        std::vector<Vec3> pts{p};
        std::vector<float> radii{girth};
        for (int i = 1; i <= steps; ++i) {
            float t = float(i) / steps;
            dir = normalize(dir + r.unit_sphere() * .4f + lee * .13f);
            p += dir * (len / steps);
            pts.push_back(p);
            radii.push_back(std::max(.0008f, girth * (1 - .88f * t)));
            bool forked = depth < 2 && r.chance(.6f);
            if (!forked || i < 2)
                continue;
            Vec3 side = Basis::from_normal(dir).to_world(radial(golden * i));
            Vec3 aim = normalize(dir * .7f + side + lee * .35f);
            dead_spray(key.child("fork", i), p, aim, len * r.range(.24f, .5f), radii.back() * .6f, depth + 1);
        }
        dead_twigs.add_strand(pts, radii, r.range(-.7f, .7f));
    }

    std::vector<int> limbs() {
        std::vector<int> live;
        constexpr int count = 10;
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("limb", i);
            Rng r(key);
            float fan = (i + .5f) / count * 2 - 1;
            float girth = r.range(.05f, .088f) * (height / 2.8f) * (.6f + .6f * env.age) * (1.1f - .3f * std::abs(fan));
            Vec3 base = on_ground(world(.1f + .1f * std::abs(fan), fan * .2f * width));
            int first = add(-1, base - up * .3f - lee * .1f, girth * 1.6f, 1, bark, stem);
            int node = add(first, base - up * .015f, girth * 1.4f, 1, bark, stem);
            float len = reach * (.9f - .22f * std::abs(fan)) * r.range(.84f, 1.02f);
            float phase = r.uniform() * kTwoPi;
            float swing = r.range(.09f, .17f);
            float lift = r.range(.05f, .3f);
            bool exposed = i % 3 == 1;
            constexpr int steps = 20;
            for (int j = 1; j <= steps; ++j) {
                float t = float(j) / steps;
                float s = .1f + len * t;
                float n = fan * width * (.2f + .27f * smoothstep(0, .7f, t)) + swing * std::sin(9.5f * t + phase) * smoothstep(0, .2f, t);
                Vec3 p = on_ground(world(s, n));
                float roof = canopy(s, n);
                // Limbs crawl over the ground, elbow up, then crawl again.
                float crawl = girth * .7f + lift * roof * smoothstep(.05f, .6f, t) + .1f * std::abs(std::sin(7 * t + phase));
                p.z += std::min(crawl, std::max(.04f, .75f * roof));
                p += r.unit_sphere() * .035f;
                float knot = 1 + (r.chance(.25f) ? r.range(.08f, .28f) : 0);
                float radius = std::max(.009f, girth * (1 - .8f * std::pow(t, .9f)) * knot);
                bool bare = exposed && t > .12f && t < .5f;
                node = add(node, p, radius, 1, bare ? silver : bark, bare ? snag : stem);
                live.push_back(node);
            }
            if (exposed)
                checking(key, first + 3, first + 11, 26);
        }
        return live;
    }

    // Leaders that once outgrew the snowpack: scoured and dead to windward,
    // with a few flagged branches surviving on the lee side.
    void leaders(std::vector<int>& live) {
        struct Leader {
            float s, n, tall, lean, girth;
        };
        constexpr Leader sites[] = {{.42f, .12f, 1, .46f, .1f},      {.28f, -.42f, .82f, .62f, .078f},
                                    {.95f, .52f, .72f, .7f, .058f},  {1.35f, -.36f, .88f, .42f, .064f},
                                    {.62f, -.86f, .5f, .9f, .045f}};
        float k = height / 2.8f;
        int id = 0;
        for (const auto& site : sites) {
            Seed key = seed.child("leader", id++);
            Rng r(key);
            Vec3 base = on_ground(world(site.s * k, site.n * k));
            float tall = height * site.tall * r.range(.94f, 1.02f);
            if (r.chance(.8f * env.wind_damage))
                tall *= r.range(.45f, .7f);
            float girth = site.girth * k * (.6f + .6f * env.age);
            int first = add(-1, base - up * .3f, girth * 1.5f, 1, bark, stem);
            int node = add(first, base - up * .01f, girth * 1.32f, 1, bark, stem);
            Vec3 dir = normalize(up + lee * site.lean * .5f);
            Vec3 p = base;
            Vec3 bow = Basis::from_normal(dir).to_world(radial(r.uniform() * kTwoPi));
            float phase = r.uniform() * kTwoPi;
            constexpr int steps = 17;
            for (int j = 1; j <= steps; ++j) {
                float t = float(j) / steps;
                Vec3 twist = bow * (.42f * std::sin(9 * t + phase)) + cross(up, bow) * (.34f * std::cos(7.3f * t + phase));
                dir = normalize(up + lee * (site.lean * (.35f + 1.1f * t)) + twist + r.unit_sphere() * .16f);
                p += dir * (tall / steps / std::max(.45f, dir.z) * lerpf(1, .92f, t));
                p.z = std::min(p.z, base.z + tall);
                float knot = 1 + (r.chance(.3f) ? r.range(.07f, .25f) : 0);
                float radius = std::max(.0055f, girth * (1 - .9f * std::pow(t, .82f)) * knot);
                bool bare = t > .2f;
                node = add(node, p, radius, 1, bare ? silver : bark, bare ? snag : stem);
                if (t < .22f) {
                    live.push_back(node);
                    continue;
                }
                bool stub = r.chance(.76f);
                float turn = r.uniform() * kTwoPi;
                if (stub) {
                    Vec3 aim = normalize(radial(turn) * .7f + lee * .75f + up * r.range(-.05f, .7f));
                    float len = tall * r.range(.1f, .27f) * (1.1f - .5f * t);
                    dead_spray(key.child("stub", j), p, aim, len, radius * .42f, 0);
                }
                float flagged = smoothstep(.2f, .45f, t) * (1 - smoothstep(.82f, 1, t));
                bool flag = r.chance(.95f * flagged * (site.tall > .6f ? 1.f : .5f));
                if (flag)
                    pennant(key.child("flag", j), p, tall, radius, t);
            }
            checking(key, first + 4, first + steps + 1, 58);
        }
    }

    // A flag branch streams downwind and thickens towards its sheltered end.
    void pennant(Seed key, Vec3 p, float tall, float radius, float t) {
        Rng r(key);
        Vec3 dir = lee + across * r.range(-.5f, .5f);
        dir = normalize(dir + up * r.range(-.05f, .32f));
        float len = tall * r.range(.21f, .37f) * (1.25f - .75f * t);
        constexpr int steps = 8;
        std::vector<Vec3> pts{p};
        std::vector<float> radii{std::min(.012f, radius * .5f)};
        float girth = radii.front();
        for (int i = 1; i <= steps; ++i) {
            float u = float(i) / steps;
            dir = normalize(dir + r.unit_sphere() * .22f + lee * .12f + up * (.05f - .2f * env.snow_load));
            p += dir * (len / steps);
            pts.push_back(p);
            radii.push_back(lerpf(girth, .0028f, u));
            if (u < .3f)
                continue;
            for (int k = 0; k < 3; ++k) {
                Vec3 side = Basis::from_normal(dir).to_world(radial(golden * (3 * i + k)));
                Vec3 aim = normalize(dir * .8f + side * r.range(.4f, .95f) + up * .42f + lee * .2f);
                Vec3 tip = p + aim * r.range(.03f, .1f);
                twigs.add_strand({p, lerp(p, tip, .5f), tip}, {.0032f, .003f, .0026f});
                float scale = r.range(.8f, 1.08f);
                tuft(r, tip, aim, scale, 1);
            }
        }
        tuft(r, p, dir, 1, 1);
        twigs.add_strand(pts, radii, r.range(-.6f, .6f));
    }

    // Join every shoot on the planed surface to the closest living limb, so
    // the cushion is carried by wood rather than scattered in space.
    void cushion(const std::vector<int>& live) {
        float step = .098f;
        auto sites = geom_ops::poisson_disk(seed.child("cushion"), {-.05f * reach, -.62f * width},
                                            {1.03f * reach, .62f * width}, step);
        int id = 0;
        for (Vec2 q : sites) {
            Seed key = seed.child("shoot", id++);
            Rng r(key);
            float roof = canopy(q.x, q.y);
            if (roof < .1f)
                continue;
            Vec3 ground_point = on_ground(world(q.x, q.y));
            Vec3 top = ground_point + up * roof;
            float eps = .06f;
            float ds = (canopy(q.x + eps, q.y) - canopy(q.x - eps, q.y)) / (2 * eps);
            float dn = (canopy(q.x, q.y + eps) - canopy(q.x, q.y - eps)) / (2 * eps);
            Vec3 normal = normalize(up - lee * clampf(ds, -2.4f, 2.4f) - across * clampf(dn, -2.4f, 2.4f));
            bool inside_rock = false;
            for (const auto& slab : slabs) {
                Vec3 d = (top - slab.center) / slab.radii.x;
                inside_rock |= length(Vec3{d.x, d.y, d.z * 1.7f}) < .52f;
            }
            // Snow grinding leaves dead patches on the exposed shoulder.
            float ice = fbm(top * 1.9f + Vec3(23), 3) + .4f * (1 - q.x / (.4f * reach)) * smoothstep(0, .2f, q.x);
            bool scoured = r.chance(smoothstep(.3f, .6f, ice + .25f * env.wind_damage));
            float thin = .5f * (1 - smoothstep(.06f, .42f, q.x / reach));
            inside_rock |= r.chance(thin);
            if (inside_rock)
                continue;
            int nearest = live.front();
            float best = 1e9f;
            for (int node : live) {
                Vec3 d = frame.nodes[size_t(node)].pos - top;
                // Growth is swept downwind, so feed from upwind wood.
                float downwind = dot(d, lee);
                float cost = dot(d, d) + (downwind > 0 ? 1.8f * downwind * downwind : 0) + (d.z > 0 ? 3 * d.z * d.z : 0);
                if (cost < best) {
                    best = cost;
                    nearest = node;
                }
            }
            Vec3 root = frame.nodes[size_t(nearest)].pos;
            Vec3 delta = top - root;
            Vec3 sway = r.unit_sphere() * (.09f * length(delta));
            Vec3 first = root + delta * .3f - up * (.1f * delta.z) + sway + lee * .03f;
            Vec3 second = root + delta * .68f + sway * .8f - up * (.05f * delta.z);
            float girth = clampf(.0045f + .0075f * length(delta), .004f, .013f);
            auto& wood = scoured ? dead_twigs : twigs;
            wood.add_strand({root, first, second, lerp(second, top, .7f), top},
                            {girth, girth * .8f, girth * .55f, girth * .4f, .0026f}, r.range(-.7f, .7f));
            if (scoured) {
                dead_spray(key.child("bare"), second, normalize(top - second + lee * .1f), .24f, girth * .5f, 1);
                continue;
            }
            Vec3 aim = normalize(normal * .8f + lee * .3f + up * .42f);
            float light = lerpf(.92f, 1.06f, saturate(normal.z));
            Vec3 tangent = Basis::from_normal(aim).to_world(radial(r.uniform() * kTwoPi));
            float scale = r.range(.86f, 1.18f);
            tuft(r, top - aim * .1f, normalize(aim + r.unit_sphere() * .22f), scale, light);
            // Two shaded tiers behind the surface close the cushion.
            for (int k = 0; k < 4; ++k) {
                float turn = kHalfPi * k + r.range(-.5f, .5f);
                Vec3 side = tangent * std::cos(turn) + cross(aim, tangent) * std::sin(turn);
                float depth = r.range(.1f, .3f);
                Vec3 foot = lerp(top, second, depth / std::max(.3f, length(top - second)));
                Vec3 lean = normalize(aim * .7f + side * r.range(.6f, 1.15f) + lee * .1f);
                Vec3 tip = foot + lean * r.range(.02f, .06f);
                twigs.add_strand({foot, lerp(foot, tip, .5f), tip}, {.0028f, .0026f, .0024f});
                float size = r.range(.78f, 1.05f);
                tuft(r, tip, lean, size, light * lerpf(.95f, .74f, depth / .3f));
            }
        }
    }

    void pine() {
        auto live = limbs();
        leaders(live);
        cushion(live);
        TubeMeshOptions o;
        o.radial_segments_base = 34;
        o.radial_segments_min = 8;
        o.subdivisions_per_segment = 5;
        o.bark_ridge_depth = .34f;
        o.bark_ridge_freq = 6;
        o.bark_vertical_scale = .2f;
        Mesh m = geom_ops::mesh_tube_graph(frame, o, seed.child("bark"));
        m.name = "Gnarled frame";
        m.uvs.clear();
        m.tangents.clear();
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            m.attrs[i].color_jitter = clampf(1.7f * fbm(p * Vec3{15, 15, 6}, 3), -1, 1);
            m.attrs[i].wear = .3f * env.weathering * saturate(-dot(m.normals[i], lee));
            m.attrs[i].height_above_ground = p.z;
        }
        out.meshes.push_back(std::move(m));
        for (auto* c : {&twigs, &dead_twigs, &checks})
            if (!c->empty())
                out.curves.push_back(std::move(*c));
    }

    // -- Fellfield detail -----------------------------------------------

    void fellfield() {
        Prototype cast;
        cast.name = "Needle duff";
        auto shed = strands("Fallen needles", dead_needle, litter, Type::FlatLinear);
        for (int i = 0; i < 260; ++i) {
            Rng r(seed.child("cast", i));
            Vec2 d = r.disk() * .2f;
            Vec3 p{d.x, d.y, .002f + .008f * r.uniform()};
            Vec3 axis = radial(r.uniform() * kTwoPi);
            axis *= r.range(.03f, .052f);
            Vec3 bow = cross(up, axis) * r.range(-.14f, .14f) + up * .003f;
            shed.add_strand({p, p + axis * .5f + bow, p + axis}, {.0006f, .0006f, .0002f}, r.range(-.9f, .9f));
        }
        cast.curves.push_back(std::move(shed));
        InstanceGroup drift{out.add_prototype(std::move(cast)), {}, {}};
        for (int i = 0; i < 560; ++i) {
            Rng r(seed.child("duff", i));
            Vec2 d = r.disk();
            Vec3 p = world(reach * (.53f + .54f * d.x), .56f * width * d.y);
            float yaw = r.uniform() * kTwoPi;
            float scale = r.range(.75f, 1.2f);
            float shade = r.range(.5f, 1.1f);
            InstanceState st;
            st.tint_scale = Vec3(shade);
            drift.add(orient(on_ground(p), up, yaw, scale), st);
        }
        out.instances.push_back(std::move(drift));

        auto live = strands("Alpine sedge", mat_id(B::LiveGrass), sedge_part, Type::FlatLinear);
        auto dry = strands("Cured sedge", mat_id(B::DryGrass), sedge_part, Type::FlatLinear);
        float cure = .42f + .5f * smoothstep(.6f, .85f, env.season) + .4f * (1 - smoothstep(.1f, .3f, env.season));
        for (int i = 0; i < 74; ++i) {
            Seed key = seed.child("sedge", i);
            Rng r(key);
            float a = r.uniform() * kTwoPi;
            float ring = r.range(.62f, 1.02f);
            Vec3 base = world(.42f * reach + std::cos(a) * ring * (.5f * reach + .8f),
                              std::sin(a) * ring * (.5f * width + .75f));
            float size = r.range(.05f, .15f);
            int count = r.range_int(60, 150);
            for (int j = 0; j < count; ++j) {
                Rng b(key.child("blade", j));
                Vec2 d = b.disk();
                Vec3 splay{d.x, d.y, 0};
                Vec3 p = on_ground(base + splay * (.55f * size)) - up * .006f;
                float tall = size * b.range(.5f, 1.15f);
                float w = b.range(.0006f, .0011f);
                Vec3 lean = splay * (.65f * tall) + lee * (.3f * tall);
                bool cured = b.chance(cure);
                (cured ? dry : live)
                    .add_strand({p, p + lean * .32f + up * (.62f * tall), p + lean + up * (.94f * tall)},
                                {w, w * .8f, .0001f}, b.range(-.85f, .7f));
            }
        }
        out.curves.push_back(std::move(live));
        out.curves.push_back(std::move(dry));
    }

    void bake() {
        std::vector<std::vector<SurfaceAttrs>> authored;
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                authored.push_back(m.attrs);
        AttrBakeOptions o;
        o.ao_radius = .14f;
        // Slabs keep an authored height so that dry stone does not turn mossy.
        o.compute_height = false;
        geom_ops::populate_surface_attrs(out, o);
        size_t k = 0;
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                m.attrs = std::move(authored[k++]);
    }

    void grow() {
        tuft_library();
        grus_sheet();
        granite_slabs();
        pine();
        fellfield();
        bake();
        double volume = 0, stone = 0;
        for (const auto& n : frame.nodes)
            if (n.parent >= 0)
                volume += kPi * n.radius * n.radius * length(n.pos - frame.nodes[size_t(n.parent)].pos);
        for (const auto& s : slabs)
            stone += 1.7 * s.radii.x * s.radii.y * s.radii.z;
        out.estimated_mass_kg = volume * 640 + stone * 2670 + 20;
        out.skeletons.push_back(std::move(frame));
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "alpine_krummholz_pine";
    out.category = "vegetation.tree";
    Krummholz(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("alpine_krummholz_pine", "vegetation.tree",
                    "Wind-flagged whitebark pine krummholz (Pinus albicaulis) sheltering behind granite slabs",
                    generate)
